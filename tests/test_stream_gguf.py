"""Offline tests: synthetic V4.1 checkpoints, the virtual pruned checkpoint and the resumable GGUF writer.

The writer test needs llama.cpp's gguf-py; it runs only when LLAMA_CPP_DIR points at a checkout
(pinned commit, see scripts/lcpp/README.md) and is skipped otherwise.
"""

from __future__ import annotations

import json
import os
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

from edgecoder.flagship import prune_checkpoint as P
from edgecoder.flagship import stream_gguf as S
from edgecoder.flagship import synthetic_v41 as T

SMALL = dict(vocab_size=512, hidden=64, n_experts=16, engram_vocab_base=40, markov_rank=16)


def _header(path: Path) -> tuple[int, dict]:
    raw = path.read_bytes()
    (n,) = struct.unpack("<Q", raw[:8])
    return 8 + n, json.loads(raw[8:8 + n])


def _tensor_raw(root: Path, name: str) -> bytes:
    wm = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    f = root / wm[name]
    start, h = _header(f)
    a, b = h[name]["data_offsets"]
    return f.read_bytes()[start + a:start + b]


@pytest.fixture(scope="module")
def tiny(tmp_path_factory) -> Path:
    return T.build_tiny_v41(tmp_path_factory.mktemp("tiny") / "full", None, T.TinyV41Config(**SMALL))


def test_synthetic_layout_matches_v41_rules(tiny):
    c = T.TinyV41Config(**SMALL)
    wm = json.loads((tiny / "model.safetensors.index.json").read_text())["weight_map"]
    cfg = json.loads((tiny / "config.json").read_text())["text_config"]
    assert len(cfg["compress_ratios"]) == c.n_layers + c.n_mtp
    assert cfg["engram_num_embeddings"] == T.engram_table_rows(c)
    for il in range(c.n_layers):
        pre = f"layers.{il}"
        assert (f"{pre}.attn.compressor.wkv.weight" in wm) == (il in c.kv_source)
        assert (f"{pre}.attn.compressor.wgate.weight" in wm) == (il in c.kv_source and c.compress_ratios[il] > 1)
        assert (f"{pre}.attn.indexer.wq_b.weight" in wm) == (il in c.index_source)
        assert (f"{pre}.engram.embed.weight" in wm) == (il in c.engram_layers)
        assert sum(1 for n in wm if n.startswith(f"{pre}.ffn.experts.")) == 6 * c.n_experts
    assert sum(1 for n in wm if n.startswith("mtp.0.ffn.experts.")) == 6 * c.dspark_experts
    # FP8 E4M3 bytes are finite; E8M0 scales are within the range converters accept
    q = np.frombuffer(_tensor_raw(tiny, "layers.0.attn.wq_a.weight"), dtype=np.uint8)
    assert not np.isin(q, [0x7F, 0xFF]).any()
    s = np.frombuffer(_tensor_raw(tiny, "layers.1.engram.embed.scale"), dtype=np.uint8)
    assert s.min() >= 3 and s.max() <= 246


def test_tied_router_has_exact_ties(tmp_path):
    root = T.build_tiny_v41(tmp_path / "tied", None, T.TinyV41Config(**SMALL, router="tied", tie_group=4))
    w = np.frombuffer(_tensor_raw(root, "layers.0.ffn.gate.weight"), dtype=np.uint16).reshape(16, -1)
    b = np.frombuffer(_tensor_raw(root, "layers.0.ffn.gate.bias"), dtype=np.float32)
    for g in range(4):
        assert (w[4 * g:4 * g + 4] == w[4 * g]).all() and (b[4 * g:4 * g + 4] == b[4 * g]).all()


def test_mask_router_bias_only_touches_removed(tiny, tmp_path):
    keep = {0: [1, 3, 5, 7, 9, 11], 2: list(range(8))}
    out = T.mask_router_bias(tiny, tmp_path / "masked", keep)
    for il in range(6):
        a = np.frombuffer(_tensor_raw(tiny, f"layers.{il}.ffn.gate.bias"), dtype=np.float32)
        m = np.frombuffer(_tensor_raw(out, f"layers.{il}.ffn.gate.bias"), dtype=np.float32)
        removed = np.setdiff1d(np.arange(16), keep.get(il, np.arange(16)))
        assert np.isneginf(m[removed]).all()
        kept = np.setdiff1d(np.arange(16), removed)
        assert (m[kept] == a[kept]).all()
    assert _tensor_raw(out, "layers.0.ffn.gate.weight") == _tensor_raw(tiny, "layers.0.ffn.gate.weight")


@pytest.mark.parametrize("mode", ["count", "pad"])
def test_plan_tensors_equal_physical_build(tiny, tmp_path, mode):
    keep = {il: sorted(np.random.default_rng(il).choice(16, size=6 + 2 * il, replace=False).tolist())
            for il in range(6)}
    kf = T.write_keep_file(tmp_path / "keep.json", keep)
    src = P.LocalSource(tiny)
    bp = P.plan(src, P.load_keep_file(kf), P.BuildOptions(nonuniform=mode))
    P.build(bp, src, tmp_path / "phys")
    pts = S.plan_tensors(bp, src)
    assert set(pts) == set(bp.weight_map())
    for name, pt in pts.items():
        assert bytes(pt.data()) == _tensor_raw(tmp_path / "phys", name), name
    # converter (SafetensorsLocal) order: shards by name, tensors by name within a shard
    order = list(pts)
    wm = bp.weight_map()
    assert order == sorted(order, key=lambda n: (wm[n], n))


def test_staging_and_engram_chunks(tiny, tmp_path):
    (tiny / "tokenizer.json").write_text("{}")
    (tiny / "tokenizer_config.json").write_text("{}")
    kf = T.write_keep_file(tmp_path / "keep.json", {il: list(range(8)) for il in range(6)})
    src = P.LocalSource(tiny)
    bp = P.plan(src, P.load_keep_file(kf))
    st = S.write_staging(bp, src, tmp_path / "stage")
    cfg = json.loads((st / "config.json").read_text())["text_config"]
    assert cfg["n_routed_experts"] == 8
    assert json.loads((st / "model.safetensors.index.json").read_text())["weight_map"] == bp.weight_map()
    pts = S.plan_tensors(bp, src)
    w, s = pts["layers.1.engram.embed.weight"], pts["layers.1.engram.embed.scale"]
    chunks = list(S.engram_row_chunks(w, s, rows_per_chunk=37))
    assert b"".join(c[0] for c in chunks) == bytes(w.data())
    assert b"".join(c[1] for c in chunks) == bytes(s.data())


def test_journal_roundtrip_and_torn_line(tmp_path):
    j = S.GGUFJournal(tmp_path / "x.journal")
    assert j.header_sha is None and not j.done
    j.reset("abc")
    j.mark("t0", 64, 10)
    j.mark("t1", 96, 20)
    with open(tmp_path / "x.journal", "a") as f:
        f.write('{"tensor": "t2", "off')  # torn write
    j2 = S.GGUFJournal(tmp_path / "x.journal")
    assert j2.header_sha == "abc"
    assert j2.is_done("t0", 64, 10) and j2.is_done("t1", 96, 20)
    assert not j2.is_done("t1", 96, 21) and not j2.is_done("t2", 128, 5)
    j2.reset("def")
    assert not S.GGUFJournal(tmp_path / "x.journal").done


LLAMA_CPP_DIR = os.environ.get("LLAMA_CPP_DIR")


@pytest.mark.skipif(not LLAMA_CPP_DIR, reason="needs LLAMA_CPP_DIR (llama.cpp checkout with gguf-py)")
def test_resumable_writer_matches_plain_writer(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(LLAMA_CPP_DIR) / "gguf-py"))
    import gguf

    W = S.resumable_writer_class(gguf.GGUFWriter)
    rng = np.random.default_rng(0)
    arrays = {f"t{i}": rng.normal(size=(7 + i, 33)).astype(np.float32) for i in range(12)}

    def write(cls, path):
        w = cls(path=None, arch="llama")
        w.add_uint32("test.n", len(arrays))
        for k, v in arrays.items():
            w.add_tensor(k, v)
        w.write_header_to_file(path=path)
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()

    write(gguf.GGUFWriter, tmp_path / "plain.gguf")
    monkeypatch.setenv("EDGECODER_GGUF_FAIL_AFTER", "5")
    with pytest.raises(RuntimeError, match="simulated crash"):
        write(W, tmp_path / "res.gguf")
    assert (tmp_path / "res.gguf.partial").exists() and not (tmp_path / "res.gguf").exists()
    monkeypatch.setenv("EDGECODER_GGUF_FAIL_AFTER", "0")
    W.written_tensors = W.resumed_tensors = 0
    write(W, tmp_path / "res.gguf")
    assert W.resumed_tensors == 5 and W.written_tensors == 7
    assert (tmp_path / "res.gguf").read_bytes() == (tmp_path / "plain.gguf").read_bytes()
    assert not (tmp_path / "res.gguf.journal").exists()
    sys.modules.pop("gguf", None)
