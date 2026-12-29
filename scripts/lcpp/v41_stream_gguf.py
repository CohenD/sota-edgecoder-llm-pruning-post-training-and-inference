#!/usr/bin/env python3
"""Expert-pruned DeepSeek-V4.1 -> GGUF in one streamed, resumable pass (no pruned safetensors on disk).

Reads the source checkpoint with HTTP byte ranges at a pinned Hub revision (or from --source-dir),
applies the builder's plan (drop / renumber experts, slice routers; everything else byte-copied)
and feeds the result to llama.cpp's own converter (``conversion/deepseek41.py``) as lazily read
tensors. The GGUF is written to ``<out>.partial`` with a journal; rerunning the same command after an
interruption re-reads only the tensors that were not yet fsynced.

Third-party code: llama.cpp's converter is imported from --llama-cpp, a checkout at a reviewed,
pinned commit (default expectation: 96ffc6887ffc1661383339799b5ec9133230cc09). Non-uniform keep
sets (``--nonuniform count``) need the per-layer expert-count patch in
``scripts/lcpp/patches/0002-dsv41-per-layer-expert-count.patch``; uniform sets and ``pad`` do not.

Modes (as convert_hf_to_gguf.py):
  main      text model incl. the Engram table (BF16, ~2x the FP8 bytes)
  no-ple    text model without the Engram table (load the table with --ple/--shard)
  ple-only  the Engram table alone; it does not depend on the keep set, so build it once
  dspark    the DSpark draft (mtp.*) as a DFLASH GGUF
--plan-only prints the exact GGUF file sizes without writing (reads headers + FP8 scale tensors).

Example (pruned model, Engram separately, both from Hub ranges):
  python scripts/lcpp/v41_stream_gguf.py --llama-cpp ~/src/llama.cpp --keep keep.json --drop-vision \
      --mode no-ple --outfile /ssd/v41-k128-no-ple.gguf
  python scripts/lcpp/v41_stream_gguf.py --llama-cpp ~/src/llama.cpp --keep keep.json --drop-vision \
      --mode ple-only --outfile /ssd/v41-engram-bf16.gguf
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import os
import sys
from pathlib import Path

from edgecoder.flagship import prune_checkpoint as P
from edgecoder.flagship import stream_gguf as S

REPO = "deepseek-ai/DeepSeek-V4.1-Flash-1214"
REVISION = "1589ebaad349c28fa53ee02584ff0b48c1728522"


def import_converter(llama_cpp: Path):
    sys.path.insert(0, str(llama_cpp))
    sys.path.insert(1, str(llama_cpp / "gguf-py"))
    import gguf  # the pinned checkout's gguf-py
    gguf.GGUFWriter = S.resumable_writer_class(gguf.GGUFWriter)
    from conversion.base import LazyTorchTensor
    from conversion.deepseek41 import DeepseekV41DSparkModel, DeepseekV41Model, _e8m0_check
    return gguf, LazyTorchTensor, DeepseekV41Model, DeepseekV41DSparkModel, _e8m0_check


def make_model_class(base, gguf, LazyTorchTensor, e8m0_check, tensors: dict[str, S.PlanTensor]):
    import torch

    class StreamedPrunedV41(base):
        model_arch = base.model_arch  # the converter requires it on every subclass

        def index_local_tensors(self, prefix: str):
            out = {}
            for name, pt in tensors.items():
                gen = lambda pt=pt: LazyTorchTensor.from_remote_tensor(pt)  # noqa: E731
                titem = self.filter_tensors((name, gen))
                self._source_tensor_names[name] = titem[0] if titem else None
                if titem:
                    out[titem[0]] = titem[1]
            return out

        def _write_engram_tables(self, layer_ids):
            # conversion/deepseek41.py _write_engram_tables, reading rows from the plan instead of local files
            parts, dim = [], None
            for bid in layer_ids:
                wn, sn = f"layers.{bid}.engram.embed.weight", f"layers.{bid}.engram.embed.scale"
                rows, d = self.model_tensors.pop(wn)().shape
                if d % 32 != 0 or tuple(self.model_tensors.pop(sn)().shape) != (rows, d // 32) or d != (dim or d):
                    raise ValueError(f"{wn}: expected one e8m0 scale per 32 elements and the same width in every layer")
                if rows != self.hparams["engram_num_embeddings"][len(parts)]:
                    raise ValueError(f"{wn}: {rows} rows, config says {self.hparams['engram_num_embeddings'][len(parts)]}")
                dim = d
                parts.append((wn, sn, rows))
            name = self.format_tensor_name(gguf.MODEL_TENSOR.PER_LAYER_TOKEN_EMBD)
            n_rows = sum(p[2] for p in parts)
            f32 = self._f32

            def chunks():
                for wn, sn, _rows in parts:
                    for qb, eb in S.engram_row_chunks(tensors[wn], tensors[sn], 1 << 18):
                        q = torch.frombuffer(bytearray(qb), dtype=torch.uint8).reshape(-1, 32)
                        e = torch.frombuffer(bytearray(eb), dtype=torch.uint8).reshape(-1, 1)
                        e8m0_check(e.numpy(), sn)
                        v = (q.view(torch.float8_e4m3fn).float() * torch.exp2(e.float() - 127)).reshape(-1, dim)
                        yield (v if f32 else v.bfloat16()).view(torch.uint8).numpy()

            qt = gguf.GGMLQuantizationType.F32 if f32 else gguf.GGMLQuantizationType.BF16
            data = sys.modules[base.__module__]._StreamedBytes((n_rows, dim * (4 if f32 else 2)), chunks)
            self.gguf_writer.add_tensor(name, data, raw_dtype=qt)

    return StreamedPrunedV41


def plan_sizes(model) -> list[dict]:
    """Exact GGUF file sizes: header, KV and tensor infos packed in memory, plus padded tensor data."""
    w = model.gguf_writer
    model.prepare_tensors()
    model.prepare_metadata(vocab_only=False)
    files = []
    w.fout = [io.BytesIO() for _ in w.tensors]
    w.path = Path("plan.gguf")
    w.state = S._writer_state(type(w).__mro__[1]).EMPTY
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_ti_data_to_file()
    for fout, tensors in zip(w.fout, w.tensors, strict=True):
        head = w.ggml_pad(fout.tell(), w.data_alignment)
        data = sum(w.ggml_pad(ti.nbytes, w.data_alignment) for ti in tensors.values())
        files.append({"n_tensors": len(tensors), "header_bytes": head, "data_bytes": data, "file_bytes": head + data})
    return files


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--llama-cpp", required=True, type=Path)
    ap.add_argument("--keep", required=True)
    ap.add_argument("--keep-name", default=None)
    ap.add_argument("--repo", default=REPO)
    ap.add_argument("--revision", default=REVISION)
    ap.add_argument("--source-dir", default=None)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--nonuniform", choices=["count", "pad"], default="count")
    ap.add_argument("--drop-vision", action="store_true")
    ap.add_argument("--tp-multiple", type=int, default=1)
    ap.add_argument("--mode", choices=["main", "no-ple", "ple-only", "dspark"], default="main")
    ap.add_argument("--outfile", type=Path, required=True)
    ap.add_argument("--outtype", choices=["bf16", "f32"], default="bf16")
    ap.add_argument("--stage", type=Path, default=None, help="staging dir (config/tokenizer/index); default <outfile>.stage/<name>")
    ap.add_argument("--model-name", default=None)
    ap.add_argument("--split-max-size", type=int, default=0, help="bytes per GGUF split (0 = one file)")
    ap.add_argument("--plan-only", action="store_true")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO)

    source = P.LocalSource(a.source_dir) if a.source_dir else P.HubSource(a.repo, a.revision, workers=a.workers)
    keep = P.load_keep_file(a.keep, a.keep_name)
    opts = P.BuildOptions(nonuniform=a.nonuniform, drop_vision=a.drop_vision, tp_multiple=a.tp_multiple)
    bp = P.plan(source, keep, opts)
    stage = a.stage or Path(str(a.outfile) + ".stage") / (a.model_name or a.outfile.stem)
    S.write_staging(bp, source, stage)
    tensors = S.plan_tensors(bp, source)

    gguf, Lazy, V41, V41D, e8m0_check = import_converter(a.llama_cpp)
    cls = make_model_class(V41D if a.mode == "dspark" else V41, gguf, Lazy, e8m0_check, tensors)
    ftype = gguf.LlamaFileType.ALL_F32 if a.outtype == "f32" else gguf.LlamaFileType.MOSTLY_BF16
    import torch
    with torch.inference_mode():
        model = cls(stage, ftype, a.outfile, eager=False, model_name=a.model_name,
                    split_max_size=a.split_max_size, ple_only=a.mode == "ple-only", no_ple=a.mode == "no-ple")
        if a.plan_only:
            files = plan_sizes(model)
            print(json.dumps({"keep_fingerprint": keep.fingerprint(), "mode": a.mode, "files": files,
                              "total_file_bytes": sum(f["file_bytes"] for f in files),
                              "source_bytes_read": getattr(source, "bytes_read", None)}, indent=1))
            return 0
        model.write()
    W = gguf.GGUFWriter
    print(json.dumps({"outfile": str(a.outfile), "keep_fingerprint": keep.fingerprint(), "mode": a.mode,
                      "tensors_written": W.written_tensors, "tensors_resumed": W.resumed_tensors,
                      "source_bytes_read": getattr(source, "bytes_read", None)}))
    return 0


if __name__ == "__main__":
    os.environ.setdefault("NO_LOCAL_GGUF", "1")
    sys.exit(main())
