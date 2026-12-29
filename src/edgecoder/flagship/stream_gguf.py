"""Streamed, resumable conversion of a *virtual* expert-pruned checkpoint to GGUF.

Method code only. The physical builder (``prune_checkpoint.py``) writes a pruned safetensors
checkpoint; this module skips that intermediate. It presents the builder's ``BuildPlan`` (pruned
names -> exact source byte ranges, renumbered experts, row-sliced routers) to a GGUF converter as
lazily read tensors, so bytes go straight from Hub range reads (or a local copy) into the GGUF:

    Hub byte ranges --(BuildPlan: drop, renumber, slice)--> converter (lazy) --> GGUF (resumable)

Peak temporary storage is the GGUF being written plus a staging directory of a few MB (config,
tokenizer, index). Memory is bounded by the largest single tensor the converter materialises.

Three pieces, none of which imports a converter, so they can be tested offline:

* :class:`PlanTensor` duck-types ``gguf.utility.RemoteTensor`` (``dtype``, ``shape``, ``data()``)
  and returns the exact output bytes of one planned tensor (``prune_checkpoint.tensor_bytes``).
* :func:`write_staging` writes the pruned ``config.json``, tokenizer files and a weight-map index.
* :func:`resumable_writer_class` wraps a ``GGUFWriter`` class: every tensor's offset is fixed by the
  (deterministic) header, so after a crash the writer re-emits the header, verifies it against the
  journal, seeks past tensors whose data was fsynced and journalled, and writes only the rest.
  Skipped tensors are never materialised, so they cost no range reads.

``scripts/lcpp/v41_stream_gguf.py`` connects these to llama.cpp's ``convert_hf_to_gguf`` at a pinned
commit (with the per-layer expert-count patch for non-uniform keep sets).
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from collections.abc import Iterator
from pathlib import Path

from edgecoder.flagship.prune_checkpoint import BuildPlan, Source, TensorPlan, pruned_configs, tensor_bytes

JOURNAL_FORMAT = "edgecoder-gguf-journal-v1"
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json")


class PlanTensor:
    """A planned output tensor that reads its bytes on demand (``RemoteTensor`` interface)."""

    def __init__(self, tp: TensorPlan, source: Source):
        self.tp, self.source = tp, source
        self.dtype = tp.dtype
        self.shape = tuple(tp.shape)
        self.size = tp.nbytes
        self.offset_start = tp.src_start
        self.url = f"plan://{tp.out_name}"

    def data(self) -> bytearray:
        b = tensor_bytes(self.tp, self.source)
        if len(b) != self.tp.nbytes:
            raise OSError(f"{self.tp.out_name}: rendered {len(b)} B, planned {self.tp.nbytes} B")
        return bytearray(b)  # writable buffer, as gguf's RemoteTensor returns

    def row_bytes(self, r0: int, r1: int) -> bytes:
        """Bytes of rows [r0, r1) of a byte-copied 2-D tensor (Engram tables), one range read."""
        if self.tp.kind != "copy":
            raise ValueError(f"{self.tp.out_name}: row reads need a byte-copied tensor, got {self.tp.kind}")
        row = self.tp.nbytes // self.tp.shape[0]
        return self.source.read(self.tp.src_shard, self.tp.src_start + r0 * row, self.tp.src_start + r1 * row)


def plan_tensors(bp: BuildPlan, source: Source) -> dict[str, PlanTensor]:
    """Model tensors (no sidecars) in the order a local converter indexes them: shard files sorted by
    name, tensors sorted by name within a shard (llama.cpp ``SafetensorsLocal``). Keeping that order
    makes the streamed GGUF byte-identical to converting the physically pruned directory."""
    out: dict[str, PlanTensor] = {}
    for sp in sorted(bp.model_shards(), key=lambda s: s.name):
        for t in sorted(sp.tensors, key=lambda t: t.out_name):
            out[t.out_name] = PlanTensor(t, source)
    return out


def _read_raw(source: Source, relpath: str) -> bytes | None:
    root = getattr(source, "root", None)
    if root is not None:
        p = Path(root) / relpath
        return p.read_bytes() if p.exists() else None
    d = source.read_json(relpath)
    return None if d is None else json.dumps(d, ensure_ascii=False).encode()


def write_staging(bp: BuildPlan, source: Source, stage_dir: str | Path) -> Path:
    """Pruned ``config.json``, the tokenizer files and a weight-map index (no weights)."""
    st = Path(stage_dir)
    st.mkdir(parents=True, exist_ok=True)
    cfgs = pruned_configs(bp, source)
    (st / "config.json").write_text(json.dumps(cfgs["config.json"], indent=2))
    for f in TOKENIZER_FILES:
        raw = _read_raw(source, f)
        if raw is None:
            raise FileNotFoundError(f"{f} not found in the source checkpoint")
        (st / f).write_bytes(raw)
    (st / "model.safetensors.index.json").write_text(json.dumps(
        {"metadata": {"total_size": bp.total_tensor_bytes(), "virtual": True}, "weight_map": bp.weight_map()}))
    return st


# ----------------------------------------------------------------------------- resumable writing


class GGUFJournal:
    """Append-only record of tensors whose data is durable in a GGUF being written.

    A line is appended only after the tensor's bytes are flushed and fsynced, so every journalled
    tensor is complete on disk. The first line pins the header (sha256 of every byte before the
    tensor data); a different header (other keep set, options or converter) invalidates the file."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.header_sha: str | None = None
        self.done: dict[str, tuple[int, int]] = {}
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    break  # torn last line after a crash: ignore it and everything after
                if rec.get("format") == JOURNAL_FORMAT:
                    self.header_sha = rec["header_sha256"]
                elif "tensor" in rec:
                    self.done[rec["tensor"]] = (rec["offset"], rec["nbytes"])

    def reset(self, header_sha: str) -> None:
        self.header_sha, self.done = header_sha, {}
        self._write_lines([{"format": JOURNAL_FORMAT, "header_sha256": header_sha}], mode="w")

    def is_done(self, name: str, offset: int, nbytes: int) -> bool:
        return self.done.get(name) == (offset, nbytes)

    def mark(self, name: str, offset: int, nbytes: int) -> None:
        self.done[name] = (offset, nbytes)
        self._write_lines([{"tensor": name, "offset": offset, "nbytes": nbytes}], mode="a")

    def _write_lines(self, recs: list[dict], mode: str) -> None:
        with open(self.path, mode) as f:
            for r in recs:
                f.write(json.dumps(r, separators=(",", ":")) + "\n")
            f.flush()
            os.fsync(f.fileno())


def _sha_prefix(path: Path, n: int, chunk: int = 16 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        left = n
        while left > 0:
            b = f.read(min(chunk, left))
            if not b:
                raise OSError(f"{path}: shorter than its header")
            h.update(b)
            left -= len(b)
    return h.hexdigest()


def _writer_state(base: type):
    return sys.modules[base.__module__].WriterState


def resumable_writer_class(base: type) -> type:
    """Subclass of a ``gguf.GGUFWriter`` class that resumes an interrupted write.

    Output goes to ``<name>.partial`` with a journal ``<name>.journal``; the final name appears
    (atomic rename) only when every tensor of that file is written. Works per split file."""

    class ResumableGGUFWriter(base):  # type: ignore[misc, valid-type]
        resumed_tensors = 0
        written_tensors = 0

        def open_output_file(self, path=None):
            if path is not None:
                self.path = path
            if self.fout is not None or self.path is None:
                return super().open_output_file(path)
            names = self.print_plan()
            self._final_names = [Path(n) for n in names]
            self._partials = [Path(str(n) + ".partial") for n in names]
            self._journals = [GGUFJournal(str(n) + ".journal") for n in names]
            self.fout = [open(p, "r+b" if p.exists() else "wb") for p in self._partials]  # noqa: SIM115 (closed by close())
            for f in self.fout:
                f.seek(0)
            self.state = _writer_state(base).EMPTY

        def write_tensors_to_file(self, *, progress: bool = False) -> None:
            self.write_ti_data_to_file()
            for i, (fout, tensors) in enumerate(zip(self.fout, self.tensors, strict=True)):
                self.write_padding(fout, fout.tell())
                fout.flush()
                data_start = fout.tell()
                hsha = _sha_prefix(self._partials[i], data_start)
                jr = self._journals[i]
                if jr.header_sha != hsha:
                    jr.reset(hsha)
                off = data_start
                for name, ti in tensors.items():
                    padded = type(self).ggml_pad(ti.nbytes, self.data_alignment)
                    if jr.is_done(name, off, ti.nbytes):
                        ti.tensor = None  # never materialised: no reads for finished tensors
                        type(self).resumed_tensors += 1
                    else:
                        fout.seek(off)
                        ti.tensor.tofile(fout)
                        if fout.tell() - off != ti.nbytes:
                            raise ValueError(f"tensor {name!r} wrote {fout.tell() - off} B, expected {ti.nbytes}")
                        self.write_padding(fout, ti.nbytes)
                        fout.flush()
                        os.fsync(fout.fileno())
                        jr.mark(name, off, ti.nbytes)
                        ti.tensor = None
                        type(self).written_tensors += 1
                        fail_after = int(os.environ.get("EDGECODER_GGUF_FAIL_AFTER", "0"))  # crash test hook
                        if fail_after and type(self).written_tensors >= fail_after:
                            raise RuntimeError(f"EDGECODER_GGUF_FAIL_AFTER={fail_after}: simulated crash")
                    off += padded
                fout.seek(off)
                fout.truncate(off)
                fout.flush()
                os.fsync(fout.fileno())
            self.state = _writer_state(base).WEIGHTS

        def close(self) -> None:
            super().close()
            for part, final, jr in zip(getattr(self, "_partials", []), getattr(self, "_final_names", []),
                                       getattr(self, "_journals", []), strict=True):
                if part.exists():
                    part.replace(final)
                    jr.path.unlink(missing_ok=True)

    return ResumableGGUFWriter


def engram_row_chunks(w: PlanTensor, s: PlanTensor, rows_per_chunk: int = 1 << 18) -> Iterator[tuple[bytes, bytes]]:
    """(E4M3 row bytes, E8M0 scale bytes) for consecutive row blocks of one Engram table."""
    rows = w.shape[0]
    if s.shape[0] != rows:
        raise ValueError("Engram weight and scale row counts differ")
    for r0 in range(0, rows, rows_per_chunk):
        r1 = min(rows, r0 + rows_per_chunk)
        yield w.row_bytes(r0, r1), s.row_bytes(r0, r1)
