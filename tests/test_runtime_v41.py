"""Offline tests for edgecoder.flagship.runtime_v41 (no network, no checkpoint, synthetic tensors only)."""

from __future__ import annotations

import types

import numpy as np
import pytest
import torch
from torch import nn

from edgecoder.flagship import runtime_v41 as R

BF16, F32 = torch.bfloat16, torch.float32


def _naive_e8m0(s):
    return torch.tensor([2.0 ** (int(v) - 127) for v in s.view(torch.uint8).flatten()], dtype=F32).view(s.shape)


def test_e8m0_to_f32_matches_definition():
    s = torch.arange(0, 255, dtype=torch.uint8)
    assert torch.equal(R.e8m0_to_f32(s), _naive_e8m0(s))


def test_deq_fp4_matches_naive():
    g = torch.Generator().manual_seed(0)
    out, inn = 8, 64
    w = torch.randint(0, 256, (out, inn // 2), dtype=torch.uint8, generator=g)
    s = torch.randint(110, 135, (out, inn // 32), dtype=torch.uint8, generator=g)
    grid = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]
    vals = torch.empty(out, inn)
    for r in range(out):
        for c in range(inn // 2):
            b = int(w[r, c])
            vals[r, 2 * c], vals[r, 2 * c + 1] = grid[b & 15], grid[b >> 4]  # low nibble first
    ref = (vals * _naive_e8m0(s).repeat_interleave(32, 1)).to(BF16)
    assert torch.equal(R.deq_fp4(w, s), ref)
    s0 = s.clone()
    s0[0, 0] = 0  # exact fp32 path for the subnormal scale
    ref0 = (vals * _naive_e8m0(s0).repeat_interleave(32, 1)).to(BF16)
    assert torch.equal(R.deq_fp4(w, s0), ref0)
    s1 = s0.clone()
    s1[1] = torch.tensor([1, 254])  # 2**-126 (products are bf16 subnormals) and 2**127
    ref1 = (vals * _naive_e8m0(s1).repeat_interleave(32, 1)).to(BF16)
    assert torch.equal(R.deq_fp4(w, s1), ref1)
    R.enable_fused_deq()
    try:
        for sx, rx in ((s, ref), (s0, ref0), (s1, ref1)):
            assert torch.equal(R.deq_fp4(w, sx), rx)
    finally:
        R._DEQ["fn"] = None


@pytest.mark.parametrize("shape", [(64, 96), (70, 100), (4096, 64)])
def test_deq_fp8_matches_naive(shape):
    g = torch.Generator().manual_seed(1)
    o, i = shape
    w = torch.randint(0, 256, (o, i), dtype=torch.uint8, generator=g)
    w[(w & 0x7F) == 0x7F] = 0  # drop NaN encodings
    s = torch.randint(100, 140, ((o + 31) // 32, (i + 31) // 32), dtype=torch.uint8, generator=g)
    sf = _naive_e8m0(s).repeat_interleave(32, 0)[:o].repeat_interleave(32, 1)[:, :i]
    ref = (w.view(torch.float8_e4m3fn).float() * sf).to(BF16)
    assert torch.equal(R.deq_fp8(w, s), ref)
    assert torch.equal(R.deq_fp8_blocks(w, s), ref)  # block-broadcast path (falls back for ragged shapes)
    s2 = s.clone()
    s2.view(-1)[:3] = torch.tensor([0, 3, 250], dtype=torch.uint8)  # subnormal/large scales
    sf2 = _naive_e8m0(s2).repeat_interleave(32, 0)[:o].repeat_interleave(32, 1)[:, :i]
    assert torch.equal(R.deq_fp8_blocks(w, s2), (w.view(torch.float8_e4m3fn).float() * sf2).to(BF16))


def test_act_quant_pow2_scale_and_fp8_values():
    x = torch.randn(3, 128, dtype=BF16) * 5
    y, s = R.act_quant(x.clone(), 32, "ue8m0")
    assert y.dtype == torch.float8_e4m3fn and s.shape == (3, 4)
    m, _ = torch.frexp(s)
    assert torch.all(m == 0.5)  # exact powers of two
    xr = R.act_quant(x.clone(), 32, "ue8m0", inplace=True)
    assert (xr.float() - x.float()).abs().max() <= x.float().abs().max() / 8


def test_fp4_act_quant_on_grid():
    x = torch.randn(2, 64, dtype=F32)
    q = R.fp4_act_quant(x.clone(), 32, inplace=True)
    amax = x.abs().unflatten(-1, (2, 32)).amax(-1, keepdim=True)
    s = R._round_scale_pow2(amax / 6.0)
    grid = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])
    v = (q.unflatten(-1, (2, 32)) / s).abs()
    assert torch.all((v.unsqueeze(-1) == grid).any(-1))


def test_sparse_attn_matches_dense_with_sink():
    torch.manual_seed(0)
    b, m, h, d, n = 1, 5, 2, 8, 7
    q = torch.randn(b, m, h, d, dtype=BF16)
    kv = torch.randn(b, n, d, dtype=BF16)
    sink = torch.randn(h)
    idx = torch.tensor([[[0, 1, 2, -1], [1, 2, 3, 4], [0, -1, -1, -1], [5, 6, 0, 1], [2, 3, 4, 5]]], dtype=torch.int32)
    out = R.sparse_attn(q, kv, sink, idx, 0.3)
    for t in range(m):
        ids = [i for i in idx[0, t].tolist() if i >= 0]
        g = kv[0, ids].float()
        sc = (q[0, t].float() @ g.T) * 0.3  # [h, k]
        mx = sc.amax(-1, keepdim=True)
        p = torch.exp(sc - mx)
        den = p.sum(-1) + torch.exp(sink - mx.squeeze(-1))
        ref = (p.to(BF16).float() @ g) / den[:, None]
        assert torch.allclose(out[0, t].float(), ref, atol=1e-2, rtol=1e-2)


def test_sparse_attn_batched_path_matches_row_loop():
    torch.manual_seed(1)
    b, m, h, d, n, k = 5, 1, 3, 16, 40, 12
    q = torch.randn(b, m, h, d, dtype=BF16)
    kv = torch.randn(b, n, d, dtype=BF16)
    sink = torch.randn(h)
    idx = torch.randint(-1, n, (b, m, k), dtype=torch.int32)
    out = R.sparse_attn(q, kv, sink, idx, 0.2)  # batched path (b*m <= q_chunk)
    for bi in range(b):
        ref = R.sparse_attn(q[bi:bi + 1], kv[bi:bi + 1], sink, idx[bi:bi + 1], 0.2)  # row loop
        assert (out[bi:bi + 1].float() - ref.float()).abs().max() <= 1e-2


def test_route_lowest_id_tiebreak_and_pruned_equals_masked():
    torch.manual_seed(0)
    n, d, k = 32, 64, 6
    w = torch.randn(n, d)
    w[10] = w[3]  # identical rows and bias: exact ties
    w[20] = w[3]
    bias = torch.randn(n) * 0.1
    bias[10] = bias[20] = bias[3] = 50.0  # force the tie group onto the top-k boundary
    bias[[0, 1, 2, 4, 5]] = 100.0
    x = torch.randn(4, d)
    wt, it = R.route(x, w, bias, k, 1.5, gate_gemm="rowdot")
    assert torch.all(it[:, :5].sort(-1).values == torch.tensor([0, 1, 2, 4, 5]))
    assert torch.all(it[:, 5] == 3)  # lowest id of the tied {3, 10, 20}
    assert torch.allclose(wt.sum(-1), torch.full((4,), 1.5))
    keep = torch.tensor(sorted(set(range(0, n, 2)) | {3}))
    allowed = torch.zeros(n, dtype=torch.bool)
    allowed[keep] = True
    wm, im = R.route(x, w, bias, k, 1.5, allowed=allowed, gate_gemm="rowdot")
    wp, ip = R.route(x, w[keep], bias[keep], k, 1.5, gate_gemm="rowdot")
    assert torch.equal(keep[ip], im) and torch.equal(wp, wm)


class _Expert(nn.Module):
    """Mirror of the reference Expert (inference/model.py:L832-L853) for the PackedMoE test."""

    def __init__(self, dim, inter, dtype=None, swiglu_limit=0.0):
        super().__init__()
        self.w1, self.w2, self.w3 = (types.SimpleNamespace() for _ in range(3))
        self.swiglu_limit = swiglu_limit

    def forward(self, x, weights=None):
        gate = R.qlinear(x, self.w1.weight).float()
        up = R.qlinear(x, self.w3.weight).float()
        up = up.clamp(-self.swiglu_limit, self.swiglu_limit)
        gate = gate.clamp(max=self.swiglu_limit)
        y = torch.nn.functional.silu(gate) * up
        if weights is not None:
            y = weights * y
        return R.qlinear(y.to(x.dtype), self.w2.weight)


class _Lin(nn.Module):
    pass


def _packed_store(n, dim, inter, seed=0):
    g = torch.Generator().manual_seed(seed)
    st = R.ResidentExpertStore("cpu")
    shapes = [(inter, dim // 2), (inter, dim // 32), (dim, inter // 2), (dim, inter // 32), (inter, dim // 2),
              (inter, dim // 32)]
    st.allocate(0, n, shapes)
    for i in range(n):
        parts = [torch.randint(0, 256, s, dtype=torch.uint8, generator=g) if j % 2 == 0 else
                 torch.randint(118, 128, s, dtype=torch.uint8, generator=g) for j, s in enumerate(shapes)]
        st.put(0, i, parts)
    return st


def _moe(store, gate_w, gate_b, allowed=None):
    args = types.SimpleNamespace(dim=64, n_activated_experts=2, route_scale=1.5, norm_topk_prob=True, gate_temp=1.0,
                                 score_func="sqrtsoftplus", moe_inter_dim=64, swiglu_limit=10.0)
    M = types.SimpleNamespace(Expert=_Expert)
    shared = nn.Identity()
    return R.PackedMoE(M, args, 0, gate_w, gate_b, shared, store, allowed=allowed, gate_gemm="rowdot")


def test_packed_moe_pruned_equals_masked():
    torch.manual_seed(0)
    n, dim = 12, 64
    full = _packed_store(n, dim, 64)
    keep = [1, 4, 5, 9, 11]
    sub = R.ResidentExpertStore("cpu")
    sub.allocate(0, len(keep), [tuple(t.shape[1:]) for t in full.layers[0]])
    for j, o in enumerate(keep):
        sub.put(0, j, list(full.expert(0, o)))
    gw, gb = torch.randn(n, dim), torch.randn(n) * 0.01
    allowed = torch.zeros(n, dtype=torch.bool)
    allowed[keep] = True
    x = torch.randn(9, dim, dtype=BF16)
    ym = _moe(full, gw, gb, allowed)(x.clone())
    yp = _moe(sub, gw[keep], gb[keep])(x.clone())
    assert torch.equal(ym, yp)
    yn = _moe(full, gw, gb)(x.clone())  # unmasked differs (sanity: the mask matters)
    assert not torch.equal(yn, ym)


class _FakeReader:
    def __init__(self, blobs):
        self.blobs, self.calls = blobs, 0

    def get(self, fname, start, end, cat="weights"):
        self.calls += 1
        return self.blobs[fname][start:end]


class _FakeSrc:
    def __init__(self, meta):
        self.meta = meta

    def weight_map(self):
        return {n: "s" for n in self.meta}

    def header(self, shard):
        return 0, self.meta, {}


def test_engram_row_cache_hits_and_dequant():
    rows, dim = 50, 64
    g = torch.Generator().manual_seed(0)
    W = torch.randint(0, 256, (rows, dim), dtype=torch.uint8, generator=g)
    W[(W & 0x7F) == 0x7F] = 0
    S = torch.randint(115, 130, (rows, dim // 32), dtype=torch.uint8, generator=g)
    blob = W.numpy().tobytes() + S.numpy().tobytes()
    meta = {"layers.1.engram.embed.weight": {"data_offsets": [0, W.numel()], "shape": [rows, dim]},
            "layers.1.engram.embed.scale": {"data_offsets": [W.numel(), W.numel() + S.numel()], "shape": [rows, dim // 32]}}
    rd = _FakeReader({"s": blob})
    cache = R.EngramRowCache(rd, _FakeSrc(meta), [1], capacity_rows=6, workers=2)
    emb = R.EngramRowsEmbedding(cache, 1, "cpu")
    ids = torch.tensor([[[3, 7, 3], [9, 7, 1]]])
    cache.prefetch(1, ids.numpy())
    out = emb(ids)
    ref = (W[ids].view(torch.float8_e4m3fn).float().unflatten(-1, (-1, 32))
           * _naive_e8m0(S[ids]).unsqueeze(-1)).flatten(-2).to(BF16)
    assert torch.equal(out, ref)
    assert cache.stats["misses"] == 4 and cache.stats["hits"] == 0 and rd.calls == 8
    cache.prefetch(1, np.array([3, 7, 12]))
    emb(torch.tensor([3, 7, 12]))
    assert cache.stats["hits"] == 2 and cache.stats["misses"] == 5
    assert len(cache.lru) <= 6  # LRU bounded


def test_byte_lru_evicts():
    c = R.ByteLRU(10)
    for i in range(5):
        c.get(i, lambda i=i: bytes(4))
    assert c.size <= 10 and c.misses == 5
    c.get(4, lambda: b"x")
    assert c.hits == 1


def test_memory_plan_exact_expert_bytes():
    mp = R.memory_plan([64] * 40, spine_runtime_bytes=10, kv_bytes=1)
    assert mp["experts_packed"] == 40 * 64 * 18_800_640
    assert mp["total"] == mp["experts_packed"] + 11


def test_host_expert_store_lru_and_equality():
    st = R.HostExpertStore("cpu", cache_bytes=8 * 18_800_640, pin=False)
    shapes = [(4, 8), (4, 1), (8, 4), (8, 1), (4, 8), (4, 1)]
    st.allocate(0, 12, shapes)
    g = torch.Generator().manual_seed(0)
    parts = [[torch.randint(0, 256, s, dtype=torch.uint8, generator=g) for s in shapes] for _ in range(12)]
    for i in range(12):
        st.put(0, i, parts[i])
    for i in range(12):
        assert all(torch.equal(a, b) for a, b in zip(st.expert(0, i), parts[i], strict=True))
    assert st.stats["misses"] == 12 and len(st.cache) == 8  # capacity floor is 8 experts
    st.expert(0, 11)
    assert st.stats["hits"] == 1
    st.drop_layer(0)
    assert not st.cache


def test_range_reader_backs_off_on_429_without_reresolving(monkeypatch):
    rr = R.RangeReader()
    rr.backoff_base = 0.0
    calls = {"resolve": 0, "get": 0}

    def fake_resolve(fname, force=False):
        calls["resolve"] += int(force)
        return "cdn.example", "/f"

    replies = [(429, {"retry-after": "0"}, b""), (503, {}, b""), (206, {}, b"abcd")]

    class FakeConn:
        def request(self, path, headers):
            calls["get"] += 1
            return replies.pop(0)

    monkeypatch.setattr(rr, "_resolve", fake_resolve)
    monkeypatch.setattr(rr, "_conn", lambda host: FakeConn())
    monkeypatch.setattr(R.time, "sleep", lambda s: None)
    assert rr.get("x.safetensors", 0, 4) == b"abcd"
    assert calls == {"resolve": 0, "get": 3}  # waited and kept the signed link; no forced re-resolve
    snap = rr.snapshot()
    assert snap["backoff"]["requests"] == 2 and snap["weights"]["bytes"] == 4


def test_range_reader_gives_up_after_bounded_backoffs(monkeypatch):
    rr = R.RangeReader()
    rr.backoff_base, rr.max_backoffs = 0.0, 3

    class FakeConn:
        def request(self, path, headers):
            return 429, {}, b""

    monkeypatch.setattr(rr, "_resolve", lambda fname, force=False: ("cdn.example", "/f"))
    monkeypatch.setattr(rr, "_conn", lambda host: FakeConn())
    monkeypatch.setattr(R.time, "sleep", lambda s: None)
    with pytest.raises(OSError, match="HTTP 429"):
        rr.get("x.safetensors", 0, 4)


class _FakeClock:
    """time.time / time.sleep stand-in: sleeping advances the clock."""

    def __init__(self, t0: float = 1000.0):
        self.t, self.slept = t0, []

    def time(self) -> float:
        return self.t

    def sleep(self, s: float) -> None:
        self.slept.append(s)
        self.t += s


def test_range_reader_429_honours_ratelimit_reset_and_pauses_all(monkeypatch):
    """A 429 carrying the Hub's ``RateLimit: ...;t=<seconds>`` waits for that reset (not the exponential cap),
    pauses every thread until then, halves the pacing rate and records the server headers and the wall time."""
    rr = R.RangeReader()
    rr.max_rps = 100.0
    clk = _FakeClock()
    monkeypatch.setattr(R.time, "time", clk.time)
    monkeypatch.setattr(R.time, "sleep", clk.sleep)
    monkeypatch.setattr(R.random, "random", lambda: 0.0)
    replies = [(429, {"ratelimit": '"resolvers";r=0;t=75', "ratelimit-policy": '"fixed window";"resolvers";q=3000;w=300',
                      "x-cache": "Error from cloudfront", "set-cookie": "dropped"}, b""), (206, {}, b"abcd")]

    class FakeConn:
        def request(self, path, headers):
            return replies.pop(0)

    monkeypatch.setattr(rr, "_resolve", lambda fname, force=False: ("cdn.example", "/f"))
    monkeypatch.setattr(rr, "_conn", lambda host: FakeConn())
    assert rr.get("x.safetensors", 0, 4) == b"abcd"
    b = rr.snapshot()["backoff"]
    assert b["requests"] == 1 and b["seconds"] == pytest.approx(75.0) and b["wall_s"] == pytest.approx(75.0)
    assert b["by_status"] == {"429@cdn": 1} and rr.max_rps == 50.0 and b["max_rps_now"] == 50.0
    smp = b["samples"][0]
    assert smp["ratelimit"].endswith("t=75") and "ratelimit-policy" in smp and "set-cookie" not in smp
    assert rr._pause_until == pytest.approx(1075.0)
    rr._throttle()  # the pause has passed on this clock: only the pacing slot (1/50 s after the retry) remains
    assert clk.t == pytest.approx(1075.0 + 1 / 50)


def test_range_reader_paces_and_counts_wall_time_of_overlapping_waits(monkeypatch):
    rr = R.RangeReader()
    rr.max_rps = 10.0
    clk = _FakeClock()
    monkeypatch.setattr(R.time, "time", clk.time)
    monkeypatch.setattr(R.time, "sleep", clk.sleep)
    for _ in range(5):
        rr._throttle()
    th = rr.snapshot()["throttle"]
    assert th["requests"] == 4 and th["seconds"] == pytest.approx(0.4) and th["wall_s"] == pytest.approx(0.4)
    # two waits that overlap in wall time count once in wall_s, twice in seconds
    with rr._lock:
        assert rr._union_wait(2000.0, 2010.0) == pytest.approx(10.0)
        assert rr._union_wait(2005.0, 2012.0) == pytest.approx(2.0)


def test_coalesced_runs_merge_adjacent_ranges_up_to_cap():
    rt = R.V41Runtime.__new__(R.V41Runtime)
    lay = {0: [("s", 0, 10), ("s", 10, 20), ("s", 100, 104)], 1: [("s", 20, 30), ("s", 30, 40), ("s", 104, 108)],
           2: [("t", 0, 10), ("t", 10, 20), ("t", 40, 44)]}
    rt._expert_ranges = lambda L, i: [(*r, "I8", [1, r[2] - r[1]]) for r in lay[i]]
    rt.coalesce_bytes = 1 << 20
    runs = rt._coalesced_runs(0, [0, 1, 2])
    assert [(r[0], r[1], r[2]) for r in runs] == [("s", 0, 40), ("s", 100, 108), ("t", 0, 20), ("t", 40, 44)]
    assert runs[0][3] == [(0, 0, 0, 10), (0, 1, 10, 20), (1, 0, 20, 30), (1, 1, 30, 40)]
    rt.coalesce_bytes = 20  # cap: at most 20 B per request
    assert [(r[1], r[2]) for r in rt._coalesced_runs(0, [0, 1]) if r[0] == "s"] == [(0, 20), (20, 40), (100, 108)]
    rt.coalesce_bytes = 0  # one request per tensor
    assert len(rt._coalesced_runs(0, [0, 1, 2])) == 9


def test_range_reader_halves_once_per_429_episode_and_recovers(monkeypatch):
    rr = R.RangeReader()
    rr.max_rps = 400.0
    clk = _FakeClock()
    monkeypatch.setattr(R.time, "time", clk.time)
    monkeypatch.setattr(R.time, "sleep", lambda s: None)  # several threads' 429s arrive at the same instant
    monkeypatch.setattr(R.random, "random", lambda: 0.0)
    for _ in range(50):  # in-flight requests of one burst all return 429
        rr._backoff(0, {"retry-after": "10"}, 429, "cdn")
    assert rr.max_rps == 200.0 and rr.snapshot()["backoff"]["requests"] == 50
    clk.t += 11  # after the pause: a new 429 starts a new episode
    rr._backoff(0, {"retry-after": "10"}, 429, "cdn")
    assert rr.max_rps == 100.0
    clk.t += 301  # quiet period: one step back up per recover_s, never above the original rate
    rr._throttle()
    assert rr.max_rps == 125.0
    rr._throttle()
    assert rr.max_rps == 125.0
    for _ in range(10):
        clk.t += 301
        rr._throttle()
    assert rr.max_rps == 400.0


def test_act_q_is_row_wise():
    """_grouped_impl quantises the activation blocks one expert group at a time; that is only safe because the
    FP8 per-32 quantisation is row-wise, so slicing before or after gives the same bits."""
    torch.manual_seed(0)
    X = (torch.randn(5, 7, 64) * torch.logspace(-3, 3, 64)).to(torch.bfloat16)
    full = R._act_q(X)
    for a, b in ((0, 2), (2, 5), (4, 5)):
        assert torch.equal(R._act_q(X[a:b]), full[a:b])


def _act_quant_oneshot(x, block_size, scale_fmt, inplace):
    """The pre-chunking act_quant body (kernel.py math), kept as the bitwise reference."""
    n = x.size(-1)
    xf = x.float().unflatten(-1, (n // block_size, block_size))
    amax = xf.abs().amax(-1, keepdim=True).clamp_min(1e-4)
    s = R._round_scale_pow2(amax * (1.0 / 448.0)) if scale_fmt is not None else amax * (1.0 / 448.0)
    y = (xf / s).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    if inplace:
        x.copy_((y.float() * s).to(x.dtype).flatten(-2))
        return x
    return y.flatten(-2), s.squeeze(-1)


def _fp4_oneshot(x, block_size, scale_dtype):
    n = x.size(-1)
    xf = x.float().unflatten(-1, (n // block_size, block_size))
    amax = xf.abs().amax(-1, keepdim=True)
    if scale_dtype == torch.float8_e4m3fn:
        s = (amax.clamp_min(6 * 2.0**-9) / 6.0).to(torch.float8_e4m3fn).float()
    else:
        s = R._round_scale_pow2(amax.clamp_min(6 * 2.0**-126) * (1.0 / 6.0))
    q = R._fp4_round((xf / s).clamp(-6.0, 6.0))
    x.copy_((q * s).to(x.dtype).flatten(-2))
    return x


@pytest.mark.parametrize("chunk", [1, 96, 1000, 1 << 22])
def test_row_chunked_activation_quant_is_bitwise_identical(monkeypatch, chunk):
    """The memory-bounded (row-chunked) quant shims give exactly the bits of the one-shot form: inplace and not,
    FP8 and FP4 (both scale formats), and qlinear's quantise-dequantise path. Chunks of 1 element, of a few rows
    with a remainder, and of everything."""
    monkeypatch.setattr(R, "QUANT_CHUNK", chunk)
    g = torch.Generator().manual_seed(7)
    x = (torch.randn(3, 7, 256, generator=g) * torch.logspace(-6, 3, 256)).to(torch.bfloat16)
    x[0, 0] = 0  # amax floor
    for bs, fmt in ((128, None), (128, "ue8m0"), (32, "ue8m0")):
        y0, s0 = _act_quant_oneshot(x.clone(), bs, fmt, False)
        y1, s1 = R.act_quant(x.clone(), bs, fmt, inplace=False)
        assert y1.shape == y0.shape and s1.shape == s0.shape
        assert torch.equal(y1.view(torch.uint8), y0.view(torch.uint8)) and torch.equal(s1, s0)
        assert torch.equal(R.act_quant(x.clone(), bs, fmt, inplace=True), _act_quant_oneshot(x.clone(), bs, fmt, True))
    for bs, sd in ((32, torch.float8_e8m0fnu), (16, torch.float8_e4m3fn)):
        assert torch.equal(R.fp4_act_quant(x.clone(), bs, True, sd), _fp4_oneshot(x.clone(), bs, sd))
    xq, s = _act_quant_oneshot(x.clone(), 32, "ue8m0", False)
    ref = (xq.float().unflatten(-1, (-1, 32)) * s.unsqueeze(-1)).flatten(-2).to(torch.bfloat16)
    assert torch.equal(R.fp8_qdq_bf16(x), ref)
    assert torch.equal(R.fp8_qdq_bf16(x.float()), ref)  # fp32 input: cast to bf16 first, as before
    xt = x.transpose(0, 1)  # non-contiguous input
    assert torch.equal(R.act_quant(xt.clone(), 128, None, inplace=True), _act_quant_oneshot(xt.clone(), 128, None, True))
    assert torch.equal(R.act_quant(xt, 128, None)[0].view(torch.uint8),
                       _act_quant_oneshot(xt, 128, None, False)[0].view(torch.uint8))


def test_act_q_equals_one_shot_qlinear_activation(monkeypatch):
    """_act_q (now fp8_qdq_bf16, row-chunked) gives the bits of the one-shot act_quant + multiply it replaced."""
    monkeypatch.setattr(R, "QUANT_CHUNK", 64)
    X = (torch.randn(5, 7, 64, generator=torch.Generator().manual_seed(3)) * torch.logspace(-3, 3, 64)).to(
        torch.bfloat16)
    xq, s = _act_quant_oneshot(X.clone(), 32, "ue8m0", False)
    assert torch.equal(R._act_q(X), (xq.float().unflatten(-1, (-1, 32)) * s.unsqueeze(-1)).flatten(-2).to(torch.bfloat16))


def test_mask_pad_indices_dspark_ring():
    """DSpark decode KV = [ring of `win` main positions ; draft block]. Slot j holds position sp - (sp - j) mod win."""
    win, sp = 8, 10  # slots hold positions 8,9,10,3,4,5,6,7 (slot 2 was just written with position 10)
    idx = torch.cat([torch.arange(win), win + torch.arange(5)]).int().view(1, 1, -1).expand(2, 5, -1)
    out = R.mask_pad_indices(idx, win + 5, torch.tensor([0, 6]), ("dspark", sp, win))
    assert torch.equal(out[0], idx[0])
    pos = {j: sp - (sp - j) % win for j in range(win)}
    want = [(-1 if j < win and pos[j] < 6 else j) for j in range(win + 5)]
    assert out[1, 0].tolist() == want and out[1, 4].tolist() == want
    assert want.count(-1) == 3  # positions 3, 4, 5


def test_dspark_acceptance_cycles():
    toks = [10, 11, 12, 13, 14, 15, 16, 17, 18]
    drafts = [[11, 12, 99, 0, 0],   # step 0: accepts 2, next cycle starts at 3
              [12, 13, 14, 15, 16],
              [13, 14, 15, 16, 17],
              [14, 15, 16, 17, 18],  # step 3: accepts all 5 -> next cycle at 9 (end)
              [0] * 5, [0] * 5, [0] * 5, [0] * 5, [0] * 5]
    a = R.dspark_acceptance(toks, drafts, 5)
    assert a["accept_len"][:4] == [2, 5, 5, 5] and a["verifiable"] == [5, 5, 5, 5, 4, 3, 2, 1, 0]
    assert a["cycle_starts"] == [0, 3] and a["cycles"] == [2, 5]
    assert a["tokens_per_iteration"] == (2 + 5) / 2 + 1
    assert a["main_forwards_spec"] == 2 and a["main_forwards_plain"] == 8
    assert a["slot_reached"][0] == 8 and a["slot_accepted"][0] == 4 and a["slot_accepted"][4] == 3


# ------------------------------------------------------------------ disk expert tier: batched reads
_DISK_SHAPES = [(4, 1024), (4, 64), (8, 512), (8, 32), (4, 1024), (4, 64)]  # 4096-B parts (O_DIRECT) + small ones


def _disk_pair(tmp_path, policy, direct, stage_slots, n=24, layers=(0, 1, 2)):
    g = torch.Generator().manual_seed(1)
    seq = R.DiskExpertStore("cpu", 0, str(tmp_path / "seq"), policy=policy, io_workers=0)
    stride = sum(-(-a * b // 4096) * 4096 for a, b in _DISK_SHAPES)
    bat = R.DiskExpertStore("cpu", 0, str(tmp_path / "bat"), policy=policy, io_workers=4, direct=direct,
                            stage_bytes=stage_slots * stride)
    for L in layers:
        for st in (seq, bat):
            st.allocate(L, n, _DISK_SHAPES)
        for i in range(n):
            parts = [torch.randint(0, 256, s, dtype=torch.uint8, generator=g) for s in _DISK_SHAPES]
            seq.put(L, i, parts)
            bat.put(L, i, parts)
    return seq, bat


@pytest.mark.parametrize("policy", ["lru", "static"])
@pytest.mark.parametrize("direct", [False, True])
@pytest.mark.parametrize("stage_slots", [1, 5, 64])
def test_disk_store_batched_reads_equal_sequential(tmp_path, policy, direct, stage_slots):
    """Same bytes, same device-cache state machine (hits, misses, policy, eviction order), call for call, with
    prefetches in between and staging from 1 slot (every read evicts) to more than a layer."""
    seq, bat = _disk_pair(tmp_path, policy, direct, stage_slots)
    rng = np.random.default_rng(0)
    try:
        for step in range(30):
            L = step % 3
            ids = sorted(rng.choice(24, size=int(rng.integers(1, 12)), replace=False).tolist())
            if step % 4 == 0:
                bat.prefetch(L, ids)  # what PackedMoE does with the layer's routed set
            a, b = R._experts_stacked(seq, L, ids), R._experts_stacked(bat, L, ids)
            assert all(torch.equal(x, y) for x, y in zip(a, b, strict=True)), (step, L, ids)
            assert list(seq.cache) == list(bat.cache)
            for k in ("hits", "misses", "h2d_bytes"):
                assert seq.stats[k] == bat.stats[k], (k, step)
        for key, tup in seq.cache.items():
            assert all(torch.equal(x, y) for x, y in zip(tup, bat.cache[key], strict=True))
        assert 0 < bat.stats["disk_reads"] <= bat.stats["misses"]
        assert bat.stats["disk_bytes"] == bat.stats["disk_reads"] * sum(a * b for a, b in _DISK_SHAPES)
        assert bat.stage_bytes_allocated() <= max(1, stage_slots) * sum(-(-a * b // 4096) * 4096
                                                                        for a, b in _DISK_SHAPES)
        if direct:
            assert bat.stats["direct_reads"] > 0  # the 4096-B parts; the 256-B ones go through the page cache
        else:
            assert bat.stats["direct_reads"] == 0
    finally:
        bat.close()


def test_disk_store_staging_reuse_and_invalidation(tmp_path):
    """Repeated misses of one layer (static cache full, as in a chunked prefill) are served from staging without a
    second read; re-allocating a layer (swap of the expert subset) drops its staged bytes."""
    seq, bat = _disk_pair(tmp_path, "static", True, 64, layers=(0,))
    try:
        ids = list(range(12, 24))  # cap 8 is filled by the first 8 misses; the rest miss every time
        R._experts_stacked(bat, 0, ids)
        reads = bat.stats["disk_reads"]
        for _ in range(3):
            out = R._experts_stacked(bat, 0, ids)
        assert bat.stats["disk_reads"] == reads and bat.stats["stage_hits"] == 3 * 4
        assert all(torch.equal(x, y) for x, y in zip(out, R._experts_stacked(seq, 0, ids), strict=True))
        bat.drop_layer(0)
        bat.allocate(0, 24, _DISK_SHAPES)
        new = [torch.full(s, 7, dtype=torch.uint8) for s in _DISK_SHAPES]
        for i in range(24):
            bat.put(0, i, new)
        out = R._experts_stacked(bat, 0, ids)
        assert all(torch.equal(x, torch.full_like(x, 7)) for x in out)
    finally:
        bat.close()
