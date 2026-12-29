"""End-to-end runtime tests on a tiny synthetic DeepSeek-V4.1-layout checkpoint (no network).

Needs the pinned reference code and tokenizer locally: set ``V41_REF_DIR`` to a directory holding
``inference/model.py``, ``inference/engram.py``, ``tokenizer.json`` and ``tokenizer_config.json`` (the files
:func:`edgecoder.flagship.runtime_v41.fetch_reference` downloads). Skipped otherwise."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pytest
import torch

from edgecoder.flagship import prune_checkpoint as P
from edgecoder.flagship import runtime_v41 as R
from edgecoder.flagship.synthetic_v41 import TinyV41Config, build_tiny_v41, hf_config

REF = os.environ.get("V41_REF_DIR")
pytestmark = pytest.mark.skipif(not REF or not Path(REF, "inference/model.py").exists(),
                                reason="V41_REF_DIR with the pinned reference code not set")


def inference_config(c: TinyV41Config) -> dict:
    tc = hf_config(c)["text_config"]
    return {
        "vocab_size": c.vocab_size, "dim": c.hidden, "moe_inter_dim": c.moe_inter, "n_layers": c.n_layers,
        "n_mtp_layers": c.n_mtp, "dspark_block_size": 5, "dspark_noise_token_id": 128799,
        "dspark_target_layer_ids": c.dspark_targets, "dspark_markov_rank": c.markov_rank,
        "dspark_n_routed_experts": c.dspark_experts, "dspark_n_activated_experts": c.dspark_top_k,
        "n_heads": c.n_heads, "n_routed_experts": c.n_experts, "n_shared_experts": 1, "n_activated_experts": c.top_k,
        "score_func": "sqrtsoftplus", "route_scale": 1.5, "swiglu_limit": 10.0, "q_lora_rank": c.q_lora,
        "head_dim": c.head_dim, "rope_head_dim": c.rope_dim, "norm_eps": 1e-20, "o_groups": c.o_groups,
        "o_lora_rank": c.o_lora, "window_size": c.sliding_window, "kv_source_layers": c.kv_source,
        "index_source_layers": c.index_source, "original_seq_len": 65536, "rope_theta": 10000, "rope_factor": 16,
        "beta_fast": 32, "beta_slow": 1, "index_n_heads": c.idx_heads, "index_head_dim": c.idx_dim,
        "index_topk": c.idx_topk, "candidate_source_layer": c.candidate_source,
        "candidate_topk_blocks": c.candidate_topk_blocks, "candidate_block_size": c.candidate_block_size,
        "hc_mult": c.hc_mult, "hc_sinkhorn_iters": 20, "hc_eps": 1e-6, "engram_layer_ids": c.engram_layers,
        "engram_vocab_size": c.engram_vocab_base, "engram_num_embeddings": tc["engram_num_embeddings"],
        "engram_max_ngram_size": c.engram_max_ngram, "engram_pad_id": 2,
        "engram_compressed_vocab_size": c.engram_compressed_vocab_size, "dtype": "fp8", "expert_dtype": "fp4",
        "compress_rope_theta": 160000, "compress_ratios": tc["compress_ratios"], "vision_n_layers": 0,
        "engram_n_heads": c.engram_heads, "engram_head_dim": c.engram_head_dim,
    }


class LocalReader:
    """RangeReader stand-in over a LocalSource (same ``get``/``snapshot`` interface)."""

    def __init__(self, src):
        self.src, self.stats = src, {}

    def get(self, f, s, e, cat="weights"):
        st = self.stats.setdefault(cat, {"bytes": 0, "requests": 0, "seconds": 0.0})
        st["bytes"] += e - s
        st["requests"] += 1
        return self.src.read(f, s, e)

    def snapshot(self):
        return {k: dict(v) for k, v in self.stats.items()}


@pytest.fixture(autouse=True)
def _restore_default_dtype():
    """V41Runtime sets the process-wide default dtype to bf16 (as the reference generate.py does); restore it
    so later test modules see float32."""
    prev = torch.get_default_dtype()
    yield
    torch.set_default_dtype(prev)


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    c = TinyV41Config(idx_topk=512, candidate_topk_blocks=64, n_experts=16, seed=3)
    d = build_tiny_v41(tmp_path_factory.mktemp("tiny") / "ckpt", REF, c)
    (d / "inference").mkdir(exist_ok=True)
    for f in ("model.py", "engram.py"):
        shutil.copyfile(Path(REF, "inference", f), d / "inference" / f)
    (d / "inference" / "config.json").write_text(json.dumps(inference_config(c)))
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(d))
    src = P.LocalSource(d)
    return c, d, tok, src


def _rt(tiny, **kw):
    _c, d, tok, src = tiny
    torch.manual_seed(0)
    kw.setdefault("gate_gemm", "rowdot")
    return R.V41Runtime(str(d), tok, src, LocalReader(src), max_seq_len=256, log=lambda *a: None, **kw)


def _keep(c):
    return P.KeepSpec.from_lists({str(L): [0, 2, 3, 5, 7, 8, 11, 14] for L in range(c.n_layers)})


def test_pruned_equals_masked_prefill_and_decode(tiny):
    c = tiny[0]
    ks = _keep(c)
    rp = _rt(tiny, keep=ks)
    mask = {L: torch.zeros(c.n_experts, dtype=torch.bool).index_fill_(0, torch.tensor(ks.keep[f"layers.{L}"]), True)
            for L in range(c.n_layers)}
    rm = _rt(tiny, keep=None, mask=mask, expert_mode="lazy")
    ids = [0, *list(range(1000, 1040))]
    fp = rp.forward(torch.tensor([ids]), 0, full_logits=True)
    fm = rm.forward(torch.tensor([ids]), 0, full_logits=True)
    assert torch.equal(fp, fm)
    pos, tp, tm = len(ids), int(fp[0, -1].argmax()), int(fm[0, -1].argmax())
    for _ in range(20):  # crosses the 16-token window and several compression groups
        lp, lm = rp.forward(torch.tensor([[tp]]), pos), rm.forward(torch.tensor([[tm]]), pos)
        assert torch.equal(lp, lm)
        tp, tm, pos = int(lp.argmax()), int(lm.argmax()), pos + 1


def test_batched_padding_is_exact(tiny):
    """Pad masking is leak-free and batching adds nothing:
    (a) a left-padded row in a batch == the same padded row alone (B=1), up to fp32 GEMM ulps, prefill and decode;
    (b) pad content outside the Engram look-back does not change any real position, bitwise (prefill + decode);
    (c) an unpadded row in a padded batch == that prompt alone (fp32 GEMM ulps).
    (A padded row differs from the unpadded prompt by a position shift: FP8/FP4 quantisation after RoPE depends on
    the absolute angle, as in the reference; not tested for equality.)"""
    c = tiny[0]
    rb = _rt(tiny, keep=_keep(c), max_batch=3)
    prompts = [[0, *list(range(500, 530))], [0, *list(range(2000, 2010))], [0, *list(range(7000, 7022))]]
    L = max(map(len, prompts))
    pad = torch.tensor([L - len(p) for p in prompts])
    look = c.engram_max_ngram - 1

    def run(rows, pads, fills, steps=4):
        ids = torch.tensor([[f] * (int(pd) - look) + [2] * look + p if pd else p
                            for p, pd, f in zip(rows, pads, fills, strict=True)])
        R.PAD_STATE["pad"] = pads if int(pads.max()) > 0 else None
        try:
            out = [rb.forward(ids, 0)]
            nxt = torch.tensor([[7] for _ in rows])
            for k in range(steps):
                out.append(rb.forward(nxt, ids.shape[1] + k))
        finally:
            R.PAD_STATE["pad"] = None
        return out

    batch = run(prompts, pad, [2, 2, 2])
    for j in range(3):
        alone_padded = run([prompts[j]], pad[j:j + 1], [2])
        # (a) equal up to fp32 ulps of GEMMs whose row count M differs (measured ~1e-6)
        assert all(float((x[j] - y[0]).abs().max()) < 1e-5 for x, y in zip(batch, alone_padded, strict=True))
    other = run(prompts, pad, [2, 9999, 123456])
    assert all(torch.equal(x, y) for x, y in zip(batch, other, strict=True))  # (b)
    alone0 = run([prompts[0]], torch.tensor([0]), [2])
    assert all(float((x[0] - y[0]).abs().max()) < 1e-5 for x, y in zip(batch, alone0, strict=True))  # (c)
    R.PAD_STATE["pad"] = None
    unmasked = rb.forward(torch.tensor([[2] * int(pad[1]) + prompts[1]]), 0)[0]
    assert not torch.equal(unmasked, batch[0][1])  # the mask matters


def test_generate_batch_runs_and_matches_single(tiny):
    c = tiny[0]
    rb = _rt(tiny, keep=_keep(c), max_batch=2)
    prompts = [[0, *list(range(300, 320))], [0, *list(range(4000, 4012))], [0, *list(range(9000, 9017))]]
    out = R.generate_batch(rb, prompts, 5, stop_ids=())
    assert len(out["groups"]) == 2  # two parity groups
    for p, row in zip(prompts, out["rows"], strict=True):
        single = rb.generate(p, 5, stop_ids=())
        assert len(row["tokens"]) == 5 and row["tokens"][0] == single["tokens"][0]


def test_grouped_experts_close_to_reference_loop(tiny):
    c = tiny[0]
    r0 = _rt(tiny, keep=_keep(c))
    r1 = _rt(tiny, keep=_keep(c), expert_group=4)
    ids = torch.tensor([[0, *list(range(3000, 3030))]])
    a, b = r0.forward(ids, 0, full_logits=True), r1.forward(ids, 0, full_logits=True)
    assert float((a - b).abs().max()) < 0.05 * float(a.abs().max())
    assert torch.equal(a.argmax(-1), b.argmax(-1)) or float((a.argmax(-1) == b.argmax(-1)).float().mean()) > 0.9


def test_grouped_token_chunking_close_to_unchunked(tiny):
    """Splitting a prefill's MoE dispatch into token chunks changes only GEMM shapes (same routing, same
    per-row quantisation, same per-token accumulation order)."""
    c = tiny[0]
    ids = torch.tensor([[0, *list(range(3000, 3060))]])
    old = R.PackedMoE.token_chunk
    try:
        R.PackedMoE.token_chunk = 0
        a = _rt(tiny, keep=_keep(c), expert_group=4).forward(ids, 0, full_logits=True)
        R.PackedMoE.token_chunk = 7
        b = _rt(tiny, keep=_keep(c), expert_group=4).forward(ids, 0, full_logits=True)
    finally:
        R.PackedMoE.token_chunk = old
    assert float((a - b).abs().max()) < 0.02 * float(a.abs().max())
    assert float((a.argmax(-1) == b.argmax(-1)).float().mean()) > 0.95


def test_engram_local_scales_equal_remote(tiny):
    c = tiny[0]
    r0 = _rt(tiny, keep=_keep(c))
    r1 = _rt(tiny, keep=_keep(c), engram_scales_local=True)
    ids = torch.tensor([[0, *list(range(100, 140))]])
    assert torch.equal(r0.forward(ids, 0, full_logits=True), r1.forward(ids, 0, full_logits=True))
    assert r1.reader.stats["engram"]["requests"] < r0.reader.stats["engram"]["requests"]


def test_engram_local_scales_gather_under_device_context(tiny):
    """forward() calls the Engram gather inside `with torch.device(rt.device)`; on a GPU that made the
    host-side index tensor a CUDA tensor (T4 run, 2026-12-22). A non-CPU default device must not leak in."""
    c = tiny[0]
    rt = _rt(tiny, keep=_keep(c), engram_scales_local=True)
    L = next(iter(rt.engram.scales))
    ids = torch.tensor([[3, 7, 3]])
    rt.engram.prefetch(L, ids.numpy())
    ref_w, ref_s = rt.engram.gather(L, ids)

    class HostOnly:  # meta indexing is permissive, so assert the index device explicitly (CUDA would raise)
        def __init__(self, t):
            self.t, self.device = t, t.device

        def __getitem__(self, i):
            assert i.device == self.device, i.device
            return self.t[i]

    rt.engram.scales[L] = HostOnly(rt.engram.scales[L])
    with torch.device("meta"):
        w, s = rt.engram.gather(L, ids)
    assert w.device.type == "cpu" and s.device.type == "cpu"
    assert torch.equal(w, ref_w) and torch.equal(s, ref_s)


def test_fused_hc_close_to_eager(tiny):
    ids = torch.tensor([[0, *list(range(1000, 1040))]])
    rt = _rt(tiny)
    M = rt.M
    eager = M.hc_split_sinkhorn
    try:
        rt2 = _rt(tiny, fuse_hc=True)
        assert M.hc_split_sinkhorn is not eager
        assert torch.equal(rt.forward(ids, 0), rt2.forward(ids, 0))  # prefill stays eager
        for k, t in enumerate((5, 9, 11)):  # decode steps use the compiled Sinkhorn
            ref = rt.forward(torch.tensor([[t]]), ids.shape[1] + k).float()
            out = rt2.forward(torch.tensor([[t]]), ids.shape[1] + k).float()
            assert (out - ref).abs().max() < 0.05 * ref.abs().max()
    finally:
        M.hc_split_sinkhorn, M._fused_hc = eager, False


def test_warm_prompts_prefetch_prefill_rows(tiny):
    c = tiny[0]
    prompts = [[0, *list(range(200, 230))], [0, *list(range(400, 421))]]
    r0 = _rt(tiny, keep=_keep(c))
    r1 = _rt(tiny, keep=_keep(c), warm_prompts=prompts)
    assert r1.engram.stats["warm_rows"] > 0
    for p in prompts:
        ids = torch.tensor([p])
        assert torch.equal(r0.forward(ids, 0, full_logits=True), r1.forward(ids, 0, full_logits=True))
    assert r1.engram.stats["misses"] == 0 and r1.engram.stats["hits"] > 0


def test_generate_batch_stop_fn_and_step_stats(tiny):
    c = tiny[0]
    rt = _rt(tiny, keep=_keep(c), max_batch=2)
    prompts = [[0, *list(range(500, 520))], [0, *list(range(600, 618))]]
    g = R.generate_batch(rt, prompts, 6, stop_fn=lambda i, toks: i == 0 and len(toks) >= 2)
    assert len(g["rows"][0]["tokens"]) == 2
    st = g["groups"][0]["steps"]
    assert st and all("net_requests" in s and "engram_misses" in s for s in st)
    assert "prefill" in g["groups"][0] and "total" in g["groups"][0]


def test_t4_options_spine_fp8_host_embed_disk_tier_are_exact(tiny, tmp_path):
    """FP8-stored spine (dequantised per call), host-RAM embedding and the memory-mapped disk expert tier (both
    cache policies) change placement only: logits must be bitwise equal to the resident bf16 arm."""
    c = tiny[0]
    ids = torch.tensor([[0, *list(range(700, 740))]])
    ref_rt = _rt(tiny, keep=_keep(c), expert_group=4)
    ref = ref_rt.forward(ids, 0, full_logits=True)
    ref_d = ref_rt.forward(torch.tensor([[9]]), ids.shape[1])
    for kw in ({"spine_fp8": True}, {"embed_mode": "host"},
               {"expert_mode": "disk", "disk_dir": str(tmp_path / "lru"), "host_cache_bytes": 3 * R.EXPERT_BYTES},
               {"expert_mode": "disk", "disk_dir": str(tmp_path / "st"), "host_cache_bytes": 3 * R.EXPERT_BYTES,
                "cache_policy": "static", "spine_fp8": True, "embed_mode": "host"}):
        rt = _rt(tiny, keep=_keep(c), expert_group=4, **kw)
        assert torch.equal(rt.forward(ids, 0, full_logits=True), ref), kw
        assert torch.equal(rt.forward(torch.tensor([[9]]), ids.shape[1]), ref_d), kw
        if kw.get("expert_mode") == "disk":
            assert rt.store.disk_bytes() > 0 and rt.store.stats["misses"] > 0
            rt.swap_keep(P.KeepSpec.from_lists({str(L): [0, 2, 3, 5, 7, 8] for L in range(c.n_layers)}))  # shrink
            assert rt.store.disk_bytes() > 0


@pytest.mark.parametrize("policy,group,stage", [("static", 4, "default"), ("lru", 4, "one-slot"),
                                                 ("static", 0, "one-slot"), ("lru", 0, "default")])
def test_disk_tier_batched_reads_equal_memory_map_path(tiny, tmp_path, policy, group, stage):
    """The disk tier's batched, concurrent reads (prefetch per layer, pinned staging shared by the token chunks of
    a prefill) against the original memory-map fault path: identical tokens and logits through a chunked batched
    prefill, decode and an expert-subset swap, and the same device-cache hits / misses / bytes."""
    c = tiny[0]
    prompts = [[0, *list(range(500, 530))], [0, *list(range(700, 718))]]  # 31 and 19 tokens: one group, pad 12
    old = R.PackedMoE.token_chunk
    outs, stores = [], []
    try:
        R.PackedMoE.token_chunk = 8  # 62 prefill tokens -> 8 chunks that re-use one layer's experts
        for io in (0, 4):
            kw = {"disk_io_workers": io, "disk_stage_bytes": 1 if stage == "one-slot" else 3 << 30}
            rt = _rt(tiny, keep=_keep(c), max_batch=2, expert_mode="disk", disk_dir=str(tmp_path / f"io{io}"),
                     host_cache_bytes=3 * R.EXPERT_BYTES, cache_policy=policy, expert_group=group, **kw)
            g = R.generate_batch(rt, prompts, 6, stop_ids=())
            rt.swap_keep(P.KeepSpec.from_lists({str(L): [0, 2, 3, 5, 7, 9] for L in range(c.n_layers)}))
            sw = rt.forward(torch.tensor([prompts[0]]), 0, full_logits=True)
            outs.append((g, sw))
            stores.append(rt.store)
    finally:
        R.PackedMoE.token_chunk = old
    (g0, sw0), (g1, sw1) = outs
    for r0, r1 in zip(g0["rows"], g1["rows"], strict=True):
        assert r0["tokens"] == r1["tokens"]
        assert [s["top_logits"] for s in r0["steps"]] == [s["top_logits"] for s in r1["steps"]]
    assert torch.equal(sw0, sw1)
    s0, s1 = stores[0].stats, stores[1].stats
    assert (s0["hits"], s0["misses"], s0["h2d_bytes"]) == (s1["hits"], s1["misses"], s1["h2d_bytes"])
    assert s0["disk_reads"] == 0 and 0 < s1["disk_reads"] <= s1["misses"]
    if stage == "default":  # the prefill's chunks read each expert of a layer once
        assert s1["stage_hits"] > 0 and s1["disk_reads"] < s1["misses"]
    stores[1].close()


def test_generate_batch_abort_fn(tiny):
    c = tiny[0]
    rt = _rt(tiny, keep=_keep(c), max_batch=2)
    prompts = [[0, *list(range(500, 520))], [0, *list(range(600, 620))]]
    g = R.generate_batch(rt, prompts, 8, abort_fn=lambda n, sec, cap: n >= 3)
    assert g["groups"][0].get("aborted") and len(g["groups"][0]["steps"]) == 3


def test_coalesced_expert_loading_is_bytewise_identical(tiny):
    """Merged range reads (fewer requests) store exactly the bytes of one read per tensor, also on a swap that
    reuses resident experts; logits are bitwise equal."""
    c, d, _tok, _src = tiny

    class Counting(P.LocalSource):
        n = 0

        def read(self, shard, start, end):
            type(self).n += 1
            return super().read(shard, start, end)

    ids = torch.tensor([[0, *list(range(300, 330))]])
    out = {}
    for cb in (0, None):
        src = Counting(d)
        rt = _rt((c, d, _tok, src), keep=_keep(c), coalesce_bytes=cb)
        out[cb] = (rt, rt.load_stats["expert_requests"], rt.forward(ids, 0, full_logits=True))
    (r0, n0, l0), (r1, n1, l1) = out[0], out[None]
    assert n0 == c.n_layers * 8 * 6 and n1 < n0
    assert torch.equal(l0, l1)
    for L in range(c.n_layers):
        for a, b in zip(r0.store.layers[L], r1.store.layers[L], strict=True):
            assert torch.equal(a, b)
    new = P.KeepSpec.from_lists({str(L): [1, 2, 3, 6, 7, 8, 12, 15] for L in range(c.n_layers)})
    r1.swap_keep(new)
    fresh = _rt((c, d, _tok, Counting(d)), keep=new, coalesce_bytes=0)
    for L in range(c.n_layers):
        for a, b in zip(r1.store.layers[L], fresh.store.layers[L], strict=True):
            assert torch.equal(a, b)


# ---------------------------------------------------------------------------- device-placement audit


class UnplacedFactoryGuard:
    """Records tensor factory calls (torch.tensor/empty/zeros/arange/...) that name no ``device=`` while forward()'s
    default-device context is active on the calling thread. On a GPU such a tensor lands on the GPU whatever the code
    meant; CPU tests cannot see that (the T4 run of 2026-12-22 died on one in the Engram gather).

    torch fills the default device into the arguments in C++ before Python modes run, so the factories are wrapped
    at the Python attribute level, and forward()'s context is marked through ``V41Runtime._device_ctx``."""

    def __init__(self, monkeypatch):
        import collections
        import contextlib
        import sys
        import threading

        from torch.utils._device import _device_constructors
        self.sites: collections.Counter = collections.Counter()
        self.active: set[int] = set()

        def site():
            f = sys._getframe(2)
            return f.f_code.co_filename, f"{Path(f.f_code.co_filename).name}:{f.f_lineno} {f.f_code.co_name}"

        def wrap(name, orig):
            def w(*a, **k):
                if threading.get_ident() in self.active and k.get("device") is None:
                    path, where = site()
                    if "/torch/" not in path:  # torch's own internals (e.g. dynamo tracing the fused kernels)
                        self.sites[(name, where)] += 1
                return orig(*a, **k)
            return w

        for f in _device_constructors():
            if getattr(torch, f.__name__, None) is f:
                monkeypatch.setattr(torch, f.__name__, wrap(f.__name__, f))

        @contextlib.contextmanager
        def ctx(rt):
            tid = threading.get_ident()
            self.active.add(tid)
            try:
                with torch.device(rt.device):
                    yield
            finally:
                self.active.discard(tid)

        monkeypatch.setattr(R.V41Runtime, "_device_ctx", ctx)

    def ours(self) -> dict:
        return {k: v for k, v in self.sites.items() if k[1].startswith("runtime_v41.py")}

    def reference(self) -> list:
        return sorted({k for k in self.sites if not k[1].startswith("runtime_v41.py")})


def test_unplaced_factory_guard_flags_only_unplaced_calls_inside_forward(tiny, monkeypatch):
    c = tiny[0]
    rt = _rt(tiny, keep=_keep(c))
    g = UnplacedFactoryGuard(monkeypatch)
    torch.tensor([1, 2])  # outside forward: not flagged
    with rt._device_ctx():
        torch.tensor([1, 2])  # flagged (what the Engram gather did before 3d92238)
        torch.zeros(2, device="cpu")  # explicit
    assert [k[0] for k in g.sites] == ["tensor"] and sum(g.sites.values()) == 1


T4_LIKE = [
    pytest.param(lambda p: {"expert_mode": "disk", "disk_dir": str(p / "d"), "host_cache_bytes": 3 * R.EXPERT_BYTES,
                            "cache_policy": "static", "embed_mode": "host", "spine_fp8": True,
                            "engram_scales_local": True, "gate_gemm": "blas", "fuse_deq": True, "fuse_hc": True,
                            "expert_group": 8, "tiebreak": "stable", "disk_io_workers": 4}, id="t4-job-options"),
    pytest.param(lambda p: {"expert_mode": "host", "host_cache_bytes": 3 * R.EXPERT_BYTES, "cache_policy": "lru"},
                 id="host-lru"),
    pytest.param(lambda p: {"expert_group": 4}, id="resident-grouped"),
    pytest.param(lambda p: {"expert_mode": "lazy"}, id="lazy"),
]


@pytest.mark.parametrize("opts", T4_LIKE)
def test_no_unplaced_tensor_factories_in_runtime_under_forward_device(tiny, tmp_path, monkeypatch, opts):
    """Every tensor factory call in runtime_v41.py that runs under forward()'s device context names its device:
    prefill, decode, a padded batched decode with DSpark drafting, and a swap. Reference-code sites are device-intended by design (the
    reference runs under a CUDA default device) and are listed, not failed."""
    c = tiny[0]
    kw = opts(tmp_path)
    rt = _rt(tiny, keep=None if kw.get("expert_mode") == "lazy" else _keep(c), max_batch=2, **kw)
    rt.load_dspark()  # the draft runs under the same device context
    g = UnplacedFactoryGuard(monkeypatch)
    ids = torch.tensor([[0, *list(range(400, 430))]])
    lg = rt.forward(ids, 0)
    rt.forward(lg.argmax(-1, keepdim=True), ids.shape[1])
    R.generate_batch(rt, [[0, *list(range(500, 520))], [0, *list(range(600, 617))]], 4, dspark=True)
    if kw.get("expert_mode") != "lazy":
        rt.swap_keep(P.KeepSpec.from_lists({str(L): [0, 2, 3, 5, 7, 9] for L in range(c.n_layers)}))
        rt.forward(ids, 0)
    print("reference sites:", g.reference())
    assert g.sites, "the guard saw no factory call at all: is forward() still using _device_ctx?"
    assert not g.ours(), g.ours()


# ---------------------------------------------------------------------------- DSpark draft head


def test_dspark_draft_shapes_routing_and_ring(tiny):
    """load_dspark builds every mtp stage with its own expert count and top-k; draft() seeds the rings at prefill
    and drafts a block per decode step (reference self-test order, inference/model.py:L1306-L1312)."""
    c = tiny[0]
    rt = _rt(tiny, keep=_keep(c))
    rt.load_dspark()
    assert len(rt.mtp) == c.n_mtp
    for s, blk in enumerate(rt.mtp):
        assert blk.ffn.n_experts == c.dspark_experts and blk.ffn.topk == c.dspark_top_k, s
        assert blk.attn.compress_ratio == 0
    ids = torch.tensor([[0, *list(range(300, 340))]])
    lg = rt.forward(ids, 0)
    assert rt.main_hidden.shape == (1, ids.shape[1], c.hidden * len(c.dspark_targets))
    nxt = lg.argmax(-1)
    assert rt.draft(nxt, 0) is None
    out, logits, conf = rt.draft(nxt, ids.shape[1] - 1, rt.main_hidden[:, -1:])
    B = rt.args.dspark_block_size
    assert out.shape == (1, B + 1) and int(out[0, 0]) == int(nxt[0])
    assert logits.shape == (1, B, c.vocab_size) and conf.shape == (1, B) and bool(torch.isfinite(conf).all())
    assert torch.equal(out[0, 1:], logits[0].argmax(-1))  # greedy: sample() at temperature 0 is argmax
    lg2 = rt.forward(nxt[:, None], ids.shape[1])
    assert rt.main_hidden.shape[1] == 1
    out2, _, _ = rt.draft(lg2.argmax(-1), ids.shape[1])
    assert out2.shape == (1, B + 1)


def test_dspark_drafting_is_lossless(tiny):
    """Greedy decoding with the draft head running after every step gives exactly the tokens and logits of plain
    greedy decoding (padded batch of two prompts): the drafts never feed back into the main model."""
    c = tiny[0]
    prompts = [[0, *list(range(500, 530))], [0, *list(range(700, 718))]]  # 31 and 19 tokens: one group, pad 12
    plain = R.generate_batch(_rt(tiny, keep=_keep(c), max_batch=2), prompts, 12)
    rt = _rt(tiny, keep=_keep(c), max_batch=2)
    rt.load_dspark()
    g0 = R.generate_batch(rt, prompts, 12)
    g1 = R.generate_batch(rt, prompts, 12, dspark=True)
    for r_plain, r0, r1 in zip(plain["rows"], g0["rows"], g1["rows"], strict=True):
        assert r1["tokens"] == r0["tokens"] == r_plain["tokens"]
        assert [s["top_logits"] for s in r1["steps"]] == [s["top_logits"] for s in r_plain["steps"]]
        d = r1["dspark"]
        assert len(d["drafts"]) == len(r1["tokens"]) and all(len(x) == 5 for x in d["drafts"])
        assert d["main_forwards_spec"] <= d["main_forwards_plain"]
    assert len(g1["groups"]) == 1 and g1["groups"][0]["pad"] == [0, 12]
    assert len(g1["groups"][0]["dspark_steps"]) == len(g1["groups"][0]["steps"])


def test_dspark_ring_mask_hides_pad_positions(tiny):
    """In a left-padded batch the draft must not see the pad positions in its ring: overwriting those ring slots
    with garbage leaves every row's draft bitwise unchanged (same shapes, so no numerics difference)."""
    c = tiny[0]
    rt = _rt(tiny, keep=_keep(c), max_batch=2)
    rt.load_dspark()
    long, short = [0, *list(range(800, 830))], [0, *list(range(900, 913))]
    pad = len(long) - len(short)
    ids = torch.tensor([long, [2] * pad + short])
    R.PAD_STATE["pad"] = torch.tensor([0, pad])
    try:
        lg = rt.forward(ids, 0)
        nxt = lg.argmax(-1)
        mh = rt.main_hidden
        rt.draft(nxt, 0, mh)
        rings = [blk.attn.window_kv_cache.clone() for blk in rt.mtp]
        ref = rt.draft(nxt, ids.shape[1] - 1, mh[:, -1:])
        win, sp = rt.args.window_size, ids.shape[1] - 1
        pad_slots = [j for j in range(win) if sp - (sp - j) % win < pad]  # ring slots holding row 1's pads
        assert pad_slots, "test needs pad positions inside the ring"
        for blk, ring in zip(rt.mtp, rings, strict=True):
            blk.attn.window_kv_cache.copy_(ring)
            blk.attn.window_kv_cache[1, pad_slots] = 1e4
        got = rt.draft(nxt, sp, mh[:, -1:])
        R.PAD_STATE["pad"] = None  # control: without the mask the garbage does reach row 1's draft
        for blk, ring in zip(rt.mtp, rings, strict=True):
            blk.attn.window_kv_cache.copy_(ring)
        ref_nomask = rt.draft(nxt, sp, mh[:, -1:])
        for blk, ring in zip(rt.mtp, rings, strict=True):
            blk.attn.window_kv_cache.copy_(ring)
            blk.attn.window_kv_cache[1, pad_slots] = 1e4
        got_nomask = rt.draft(nxt, sp, mh[:, -1:])
    finally:
        R.PAD_STATE["pad"] = None
    for x, y in zip(ref, got, strict=True):
        assert torch.equal(x, y)
    assert not torch.equal(ref_nomask[1][1], got_nomask[1][1])
