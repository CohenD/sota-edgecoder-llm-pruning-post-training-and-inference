"""Offline tests of the streamed expert-pruning builder on a tiny synthetic V4.1-like checkpoint."""

from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from edgecoder.flagship import prune_checkpoint as P

E, E_MTP, DIM, INTER, TOPK = 8, 4, 64, 32, 2


def _blob(shape, dtype, seed):
    g = torch.Generator().manual_seed(seed)
    n = 1
    for s in shape:
        n *= s
    size = {"BF16": 2, "F32": 4}.get(dtype, 1)
    return torch.randint(0, 256, (n * size,), generator=g, dtype=torch.uint8).numpy().tobytes()


def _write_st(path: Path, tensors: dict[str, tuple[str, list[int], bytes]]):
    h, off, data = {"__metadata__": {"format": "pt"}}, 0, b""
    for n, (dt, shp, b) in tensors.items():
        h[n] = {"dtype": dt, "shape": shp, "data_offsets": [off, off + len(b)]}
        off += len(b)
        data += b
    js = json.dumps(h).encode()
    js += b" " * ((8 - len(js) % 8) % 8)
    path.write_bytes(struct.pack("<Q", len(js)) + js + data)


def _bias(n, seed):
    g = torch.Generator().manual_seed(seed)
    return (torch.rand(n, generator=g) * 4).numpy().astype("<f4").tobytes()


def make_ckpt(root: Path, extra: dict | None = None, cfg_extra: dict | None = None) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    shards: dict[str, dict] = {"model-00001-of-00003.safetensors": {}, "model-00002-of-00003.safetensors": {},
                               "model-00003-of-00003.safetensors": {}}
    s1, s2, s3 = shards.values()
    seed = 0
    s1["embed.weight"] = ("BF16", [16, DIM], _blob([16, DIM], "BF16", 1))
    s1["vision.blocks.0.mlp.w1.weight"] = ("BF16", [8, 8], _blob([8, 8], "BF16", 2))
    for L, sh in ((0, s1), (1, s2)):
        p = f"layers.{L}"
        sh[f"{p}.attn.wq_a.weight"] = ("F8_E4M3", [32, DIM], _blob([32, DIM], "F8_E4M3", 10 + L))
        sh[f"{p}.attn.wq_a.scale"] = ("F8_E8M0", [1, 2], _blob([1, 2], "F8_E8M0", 20 + L))
        sh[f"{p}.ffn.gate.weight"] = ("BF16", [E, DIM], _blob([E, DIM], "BF16", 30 + L))
        sh[f"{p}.ffn.gate.bias"] = ("F32", [E], _bias(E, 40 + L))
        sh[f"{p}.ffn.gate.bias_vl"] = ("F32", [E], _bias(E, 50 + L))
        for w in ("w1", "w2", "w3"):
            sh[f"{p}.ffn.shared_experts.{w}.weight"] = ("F8_E4M3", [INTER, DIM], _blob([INTER, DIM], "F8_E4M3", 60 + L))
            sh[f"{p}.ffn.shared_experts.{w}.scale"] = ("F8_E8M0", [1, 2], _blob([1, 2], "F8_E8M0", 70 + L))
        for e in sorted(range(E), key=str):  # string order, as in the real shards
            for w in ("w1", "w2", "w3"):
                shp = [INTER, DIM // 2] if w != "w2" else [DIM, INTER // 2]
                ssh = [INTER, DIM // 32] if w != "w2" else [DIM, INTER // 32]
                seed += 1
                sh[f"{p}.ffn.experts.{e}.{w}.scale"] = ("F8_E8M0", ssh, _blob(ssh, "F8_E8M0", 1000 + seed))
                sh[f"{p}.ffn.experts.{e}.{w}.weight"] = ("I8", shp, _blob(shp, "I8", 5000 + seed))
    s2["layers.1.engram.embed.weight"] = ("F8_E4M3", [40, 32], _blob([40, 32], "F8_E4M3", 90))
    s2["layers.1.engram.embed.scale"] = ("F8_E8M0", [40, 1], _blob([40, 1], "F8_E8M0", 91))
    s3["mtp.0.ffn.gate.weight"] = ("BF16", [E_MTP, DIM], _blob([E_MTP, DIM], "BF16", 92))
    s3["mtp.0.ffn.gate.bias"] = ("F32", [E_MTP], _bias(E_MTP, 93))
    for e in range(E_MTP):
        for w in ("w1", "w2", "w3"):
            shp = [INTER, DIM // 2] if w != "w2" else [DIM, INTER // 2]
            ssh = [INTER, DIM // 32] if w != "w2" else [DIM, INTER // 32]
            s3[f"mtp.0.ffn.experts.{e}.{w}.weight"] = ("I8", shp, _blob(shp, "I8", 7000 + e))
            s3[f"mtp.0.ffn.experts.{e}.{w}.scale"] = ("F8_E8M0", ssh, _blob(ssh, "F8_E8M0", 8000 + e))
    s3["head.weight"] = ("BF16", [16, DIM], _blob([16, DIM], "BF16", 99))
    for n, v in (extra or {}).items():
        s3[n] = v
    wm = {}
    for fname, ts in shards.items():
        _write_st(root / fname, ts)
        wm.update({n: fname for n in ts})
    total = sum(len(b) for ts in shards.values() for _, _, b in ts.values())
    (root / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": total},
                                                                   "weight_map": wm}))
    tc = {"n_routed_experts": E, "num_experts_per_tok": TOPK, "dspark_n_routed_experts": E_MTP,
          "dspark_num_experts_per_tok": TOPK, "topk_method": "noaux_tc", **(cfg_extra or {})}
    (root / "config.json").write_text(json.dumps({"text_config": tc, "vision_config": {"x": 1}}))
    (root / "inference").mkdir(exist_ok=True)
    (root / "inference" / "config.json").write_text(json.dumps({"n_routed_experts": E, "n_activated_experts": TOPK}))
    return root


def _read_st(path: Path) -> dict[str, tuple[str, list[int], bytes]]:
    raw = path.read_bytes()
    (n,) = struct.unpack("<Q", raw[:8])
    h = json.loads(raw[8:8 + n])
    h.pop("__metadata__", None)
    return {k: (m["dtype"], m["shape"], raw[8 + n + m["data_offsets"][0]:8 + n + m["data_offsets"][1]])
            for k, m in h.items()}


def _all(d: Path) -> dict:
    out = {}
    for f in sorted(d.glob("*.safetensors")):
        out.update(_read_st(f))
    return out


KEEP = {"0": [6, 1, 3, 4], "1": [0, 2, 5, 7]}


def _keepfile(tmp: Path, layers=None, mtp=None) -> Path:
    p = tmp / "keep.json"
    p.write_text(json.dumps({"layers": layers or KEEP, **({"mtp": mtp} if mtp else {})}))
    return p


@pytest.fixture
def ckpt(tmp_path):
    return make_ckpt(tmp_path / "src")


def test_renumber_slice_and_copy(ckpt, tmp_path):
    ks = P.load_keep_file(_keepfile(tmp_path))
    src = P.LocalSource(ckpt)
    bp = P.plan(src, ks)
    P.build(bp, src, tmp_path / "out", log=lambda s: None, min_free_bytes=0)
    a, b = _all(ckpt), _all(tmp_path / "out")
    for L, kept in KEEP.items():
        kept = sorted(kept)
        for new, old in enumerate(kept):  # renumbered contiguously, ascending original order
            for part in P.EXPERT_PARTS:
                assert b[f"layers.{L}.ffn.experts.{new}.{part}"] == a[f"layers.{L}.ffn.experts.{old}.{part}"]
        assert not any(n.startswith(f"layers.{L}.ffn.experts.{len(kept)}.") for n in b)
        for part, rb in (("weight", DIM * 2), ("bias", 4), ("bias_vl", 4)):
            dt, shp, src_b = a[f"layers.{L}.ffn.gate.{part}"]
            dt2, shp2, out_b = b[f"layers.{L}.ffn.gate.{part}"]
            assert dt2 == dt and shp2[0] == len(kept) and shp2[1:] == shp[1:]
            assert out_b == b"".join(src_b[r * rb:(r + 1) * rb] for r in kept)
    for n, v in a.items():  # everything that is not a routed expert or a gate is byte-identical
        if ".ffn.experts." in n and not n.startswith("mtp."):
            continue
        if ".ffn.gate." in n and not n.startswith("mtp."):
            continue
        assert b[n] == v, n
    n_exp_out = sum(1 for n in b if ".ffn.experts." in n and n.startswith("layers."))
    assert n_exp_out == 2 * 4 * 6
    cfg = json.loads((tmp_path / "out" / "config.json").read_text())
    assert cfg["text_config"]["n_routed_experts"] == 4 and "n_routed_experts_per_layer" not in cfg["text_config"]
    assert cfg["text_config"]["dspark_n_routed_experts"] == E_MTP  # DSpark untouched by default
    inf = json.loads((tmp_path / "out" / "inference" / "config.json").read_text())
    assert inf["n_routed_experts"] == 4
    idx = json.loads((tmp_path / "out" / "model.safetensors.index.json").read_text())
    assert set(idx["weight_map"]) == set(b)
    assert idx["metadata"]["total_size"] == sum(len(v[2]) for v in b.values())
    man = json.loads((tmp_path / "out" / "prune_manifest.json").read_text())
    assert man["complete"] and man["keepset"]["sha256"] == ks.fingerprint()
    for sh, rec in man["shards"].items():
        assert rec["sha256"] == hashlib.sha256((tmp_path / "out" / sh).read_bytes()).hexdigest()
        for t in rec["tensors"]:
            assert t["sha256"] == hashlib.sha256(b[t["out_name"]][2]).hexdigest()


def test_safetensors_library_reads_output(ckpt, tmp_path):
    safetensors = pytest.importorskip("safetensors")
    ks = P.load_keep_file(_keepfile(tmp_path))
    src = P.LocalSource(ckpt)
    P.build(P.plan(src, ks), src, tmp_path / "out", log=lambda s: None, min_free_bytes=0)
    with safetensors.safe_open(str(tmp_path / "out" / "model-00001-of-00003.safetensors"), "pt") as f:
        w = f.get_tensor("layers.0.ffn.gate.weight")
        assert w.dtype == torch.bfloat16 and tuple(w.shape) == (4, DIM)
        assert f.metadata()["edgecoder_keepset_sha256"] == ks.fingerprint()


def test_deterministic_and_resumable(ckpt, tmp_path):
    ks = P.load_keep_file(_keepfile(tmp_path))
    src = P.LocalSource(ckpt)
    bp = P.plan(src, ks)
    logs: list[str] = []
    P.build(bp, src, tmp_path / "o1", log=logs.append, min_free_bytes=0)
    P.build(P.plan(src, ks), src, tmp_path / "o2", log=lambda s: None, min_free_bytes=0)
    for f in sorted((tmp_path / "o1").glob("*.safetensors")):
        assert f.read_bytes() == (tmp_path / "o2" / f.name).read_bytes()
    logs.clear()
    P.build(bp, src, tmp_path / "o1", log=logs.append, verify_existing=True, min_free_bytes=0)
    assert sum("skipping" in s for s in logs) == 3
    # a corrupted shard is detected with verify_existing and rebuilt to the same bytes
    f = tmp_path / "o1" / "model-00002-of-00003.safetensors"
    good = f.read_bytes()
    f.write_bytes(good[:-1] + bytes([good[-1] ^ 1]))
    logs.clear()
    P.build(bp, src, tmp_path / "o1", log=logs.append, verify_existing=True, min_free_bytes=0)
    assert any("stale marker" in s for s in logs) and f.read_bytes() == good
    # a different expert-subset changes the header fingerprint, so old shards are not reused
    ks2 = P.KeepSpec.from_lists({"0": [0, 1, 2, 3], "1": [0, 2, 5, 7]})
    logs.clear()
    P.build(P.plan(src, ks2), src, tmp_path / "o1", log=logs.append, min_free_bytes=0)
    assert not any("skipping" in s for s in logs)


def test_fingerprint_canonical():
    a = P.KeepSpec.from_lists({"0": [3, 1, 2], "1": [5, 4]})
    b = P.KeepSpec.from_lists({"1": [4, 5], "0": [1, 2, 3]})
    c = P.KeepSpec.from_lists({"0": [1, 2, 3], "1": [4, 6]})
    assert a.fingerprint() == b.fingerprint() != c.fingerprint()
    with pytest.raises(P.PruneError):
        P.KeepSpec.from_lists({"0": [1, 1, 2]})


def test_nonuniform_count_and_pad(ckpt, tmp_path):
    lay = {"0": [1, 3, 4, 6], "1": [0, 7]}
    ks = P.load_keep_file(_keepfile(tmp_path, lay))
    src = P.LocalSource(ckpt)
    P.build(P.plan(src, ks), src, tmp_path / "cnt", log=lambda s: None, min_free_bytes=0)
    tc = json.loads((tmp_path / "cnt" / "config.json").read_text())["text_config"]
    assert tc["n_routed_experts"] == 4 and tc["n_routed_experts_per_layer"] == [4, 2]
    b = _all(tmp_path / "cnt")
    assert b["layers.1.ffn.gate.weight"][1] == [2, DIM]
    P.build(P.plan(src, ks, P.BuildOptions(nonuniform="pad")), src, tmp_path / "pad", log=lambda s: None,
            min_free_bytes=0)
    tc = json.loads((tmp_path / "pad" / "config.json").read_text())["text_config"]
    assert tc["n_routed_experts"] == 4 and "n_routed_experts_per_layer" not in tc
    p = _all(tmp_path / "pad")
    assert p["layers.1.ffn.gate.weight"][1] == [4, DIM]
    bias = torch.frombuffer(bytearray(p["layers.1.ffn.gate.bias"][2]), dtype=torch.float32)
    assert torch.isinf(bias[2:]).all() and (bias[2:] < 0).all() and torch.isfinite(bias[:2]).all()
    assert p["layers.1.ffn.experts.3.w1.weight"][2] == bytes(len(p["layers.1.ffn.experts.3.w1.weight"][2]))
    assert p["layers.1.ffn.experts.1.w2.scale"] == _all(ckpt)["layers.1.ffn.experts.7.w2.scale"]


def test_dspark_pruned_consistently_when_listed(ckpt, tmp_path):
    ks = P.load_keep_file(_keepfile(tmp_path, mtp={"0": [0, 3, 2]}))
    src = P.LocalSource(ckpt)
    P.build(P.plan(src, ks), src, tmp_path / "o", log=lambda s: None, min_free_bytes=0)
    a, b = _all(ckpt), _all(tmp_path / "o")
    assert b["mtp.0.ffn.experts.2.w1.weight"] == a["mtp.0.ffn.experts.3.w1.weight"]
    assert "mtp.0.ffn.experts.3.w1.weight" not in b
    assert json.loads((tmp_path / "o" / "config.json").read_text())["text_config"]["dspark_n_routed_experts"] == 3


def test_full_router_sidecar(ckpt, tmp_path):
    ks = P.load_keep_file(_keepfile(tmp_path))
    src = P.LocalSource(ckpt)
    P.build(P.plan(src, ks), src, tmp_path / "plain", log=lambda s: None, min_free_bytes=0)
    bp = P.plan(src, ks, P.BuildOptions(keep_full_router=True))
    P.build(bp, src, tmp_path / "side", log=lambda s: None, min_free_bytes=0)
    # model shards and index are bit-identical with and without the option
    for f in sorted((tmp_path / "plain").glob("model-*.safetensors")):
        assert f.read_bytes() == (tmp_path / "side" / f.name).read_bytes()
    assert (tmp_path / "plain" / "model.safetensors.index.json").read_bytes() == \
        (tmp_path / "side" / "model.safetensors.index.json").read_bytes()
    side = _read_st(tmp_path / "side" / P.ROUTER_SIDECAR)
    a = _all(ckpt)
    for L, kept in KEEP.items():
        for part in ("weight", "bias", "bias_vl"):
            assert side[f"layers.{L}.ffn.gate.full_{part}"] == a[f"layers.{L}.ffn.gate.{part}"]
        ids = torch.frombuffer(bytearray(side[f"layers.{L}.ffn.gate.kept_ids"][2]), dtype=torch.int32).tolist()
        assert ids == sorted(kept)
    man = json.loads((tmp_path / "side" / "prune_manifest.json").read_text())
    assert man["shards"][P.ROUTER_SIDECAR]["sidecar"] and man["totals"]["sidecar_file_bytes"] > 0
    assert P.ROUTER_SIDECAR not in set(json.loads((tmp_path / "side" / "model.safetensors.index.json")
                                                  .read_text())["weight_map"].values())


def test_drop_options(ckpt, tmp_path):
    ks = P.load_keep_file(_keepfile(tmp_path))
    src = P.LocalSource(ckpt)
    bp = P.plan(src, ks, P.BuildOptions(drop_vision=True, drop_dspark=True))
    names = set(bp.weight_map())
    assert not any(n.startswith(("vision.", "mtp.")) or n.endswith("bias_vl") for n in names)
    assert "layers.1.engram.embed.weight" in names and "head.weight" in names


@pytest.mark.parametrize("extra,cfg,keep,msg", [
    ({"layers.0.ffn.tid2eid": ("I32", [16, 2], bytes(128))}, None, None, "hash"),
    (None, {"n_group": 8, "topk_group": 4}, None, "group"),
    (None, {"n_hash_layers": 3}, None, "hash"),
    (None, None, {"0": [1, 2, 3, 4]}, "no entry"),
    (None, None, {"0": [1], "1": [0, 2]}, "top-k"),
    (None, None, {"0": [1, 2, 3, 9], "1": [0, 2]}, "lie in"),
    ({"layers.1.ffn.expert_load": ("F32", [E], bytes(4 * E))}, None, None, "unrecognised"),
])
def test_refusals(tmp_path, extra, cfg, keep, msg):
    root = make_ckpt(tmp_path / "src", extra=extra, cfg_extra=cfg)
    with pytest.raises(P.PruneError, match=msg):
        P.plan(P.LocalSource(root), P.KeepSpec.from_lists(keep or KEEP))


def test_tp_multiple(ckpt):
    with pytest.raises(P.PruneError, match="multiple"):
        P.plan(P.LocalSource(ckpt), P.KeepSpec.from_lists({"0": [1, 2, 3], "1": [0, 2, 5]}),
               P.BuildOptions(tp_multiple=2))


def test_keep_from_ranking():
    rank = {0: list(range(383, -1, -1)), 1: list(range(384))}
    for r, n in ((0.5, 192), (0.65, 250), (0.75, 288), (0.8, 307), (0.85, 326)):
        ks = P.keep_from_ranking(rank, r)
        assert ks.counts() == {"layers.0": n, "layers.1": n}
        assert ks.keep["layers.0"] == tuple(range(384 - n, 384))
    assert P.keep_from_ranking(rank, 0.65, multiple=8).counts()["layers.0"] == 248
    assert P.keep_from_ranking(rank, {0: 0.5, 1: 0.85}).counts() == {"layers.0": 192, "layers.1": 326}


# ---------------------------------------------------------------- routing semantics on synthetic data


def _ref_gate(x, w, b, topk, allowed=None):
    """Reference Gate.forward (sqrt-softplus, selection-only bias, renormalised x route_scale)."""
    s = F.softplus(F.linear(x.float(), w.float())).sqrt()
    biased = s + b
    if allowed is not None:
        biased = biased.masked_fill(~allowed, float("-inf"))
    idx = biased.topk(topk, dim=-1)[1]
    wt = s.gather(1, idx)
    wt = wt / (wt.sum(-1, keepdim=True) + 1e-20) * 1.5
    return wt, idx


def _moe(x, wt, idx, experts):
    y = torch.zeros(x.shape[0], experts[0].shape[0], dtype=torch.float32)
    for i in range(len(experts)):  # ascending id, as inference/model.py L897-L902
        r, slot = torch.where(idx == i)
        if len(r):
            y[r] += (x[r].float() @ experts[i].T) * wt[r, slot, None]
    return y


def test_masked_equals_pruned_routing_and_moe():
    torch.manual_seed(0)
    prev = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        n_exp, dim, k = 384, 256, 6
        x = torch.randn(64, dim).to(torch.bfloat16)
        w = (torch.randn(n_exp, dim) * 0.05).to(torch.bfloat16)
        b = torch.rand(n_exp) * 20
        keep = torch.sort(torch.randperm(n_exp)[:288]).values
        allowed = torch.zeros(n_exp, dtype=torch.bool)
        allowed[keep] = True
        wm, im = _ref_gate(x, w, b, k, allowed.expand(64, -1))
        wp, ip = _ref_gate(x, w[keep], b[keep], k)
        assert torch.equal(keep[ip], im) and torch.equal(wp, wm)  # one-to-one picks, identical weights
        assert torch.allclose(wm.sum(-1), torch.full((64,), 1.5))
        ex = [torch.randn(8, dim) for _ in range(n_exp)]
        assert torch.equal(_moe(x, wm, im, ex), _moe(x, wp, ip, [ex[i] for i in keep.tolist()]))
    finally:
        torch.set_num_threads(prev)
