"""Physical expert pruning of a DeepSeek-V4.1-style safetensors checkpoint, streamed shard by shard.

Method code only: this module contains no expert-subset data and no results. The caller supplies a
per-layer kept-expert-id file; the builder

* drops every removed routed expert (``<prefix>.ffn.experts.<e>.w{1,2,3}.{weight,scale}``: packed
  MXFP4 weights *and* their E8M0 block scales),
* renumbers the kept experts contiguously, preserving ascending original-id order,
* slices every expert-indexed router tensor (``ffn.gate.weight`` rows, ``ffn.gate.bias``,
  ``ffn.gate.bias_vl``) with the same index list,
* copies every other tensor byte for byte (shared experts, attention, compressor/indexer, Engram
  tables and projections, hyper-connection params, norms, embedding/head, DSpark ``mtp.*``,
  vision), so dtypes, shapes, scales and block layouts of untouched tensors are unchanged,
* refuses layouts it cannot prune exactly: hash/token-id routing tables (``tid2eid``-style),
  group-limited routing (``n_group``/``topk_group`` > 1), a pruned layer without a learned gate,
  any unknown tensor indexed by expert id, or fewer kept experts than the layer's top-k.

Why ascending order matters (DeepSeek-V4.1 reference, ``inference/model.py`` at the pinned revision):
the MoE accumulates expert outputs into an fp32 buffer in ascending expert id (L897-L902), and the
gate's top-k breaks exact ties by index. Keeping the original relative order makes the pruned
model's accumulation order identical to the masked full model's, which is what allows a
bit-identical equivalence (see ``docs/methods/v41_expert_pruning_build.md``).

Non-uniform retention. The reference ``ModelArgs`` has one ``n_routed_experts`` for all backbone
layers (``inference/model.py:L63``, ``get_moe_config`` L142-L149). Two output representations:

* ``count`` (default): every pruned layer stores exactly its kept experts. ``n_routed_experts`` is
  set to the per-layer count when uniform; otherwise to the maximum, plus a per-layer list
  ``n_routed_experts_per_layer``. A runtime must read the list (the reference needs a 3-line
  change in ``get_moe_config``); tensor shapes are self-describing (gate rows = layer count).
* ``pad``: layers with fewer kept experts are padded up to the maximum with zero experts whose
  selection bias is ``-inf`` (never selected, since every layer keeps >= top-k real experts).
  Uniform shapes, runs on unmodified runtimes, costs one expert's bytes per padded slot.

Output determinism: tensor order, header bytes, and contents are a pure function of (source
headers, keep file, options); shards are written to a temporary name, fsynced, then renamed, and a
per-shard done-marker records sizes and sha256 so a rerun skips finished shards.
"""

from __future__ import annotations

import concurrent.futures as cf
import hashlib
import json
import math
import os
import re
import struct
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

BUILDER_VERSION = "1.0.0"
KEEPSET_FORMAT = "edgecoder-keepset-v1"

DTYPE_SIZE = {"BF16": 2, "F16": 2, "F32": 4, "F64": 8, "I8": 1, "U8": 1, "I16": 2, "I32": 4, "I64": 8,
              "F8_E4M3": 1, "F8_E5M2": 1, "F8_E8M0": 1, "BOOL": 1}

EXPERT_RE = re.compile(r"^(?P<prefix>(?:layers|mtp)\.\d+)\.ffn\.experts\.(?P<eid>\d+)\.(?P<rest>.+)$")
EXPERT_PARTS = ("w1.weight", "w1.scale", "w2.weight", "w2.scale", "w3.weight", "w3.scale")
GATE_RE = re.compile(r"^(?P<prefix>(?:layers|mtp)\.\d+)\.ffn\.gate\.(?P<part>weight|bias|bias_vl)$")
FFN_RE = re.compile(r"^(?P<prefix>(?:layers|mtp)\.\d+)\.ffn\.(?P<rest>.+)$")
HASH_ROUTING_RE = re.compile(r"(tid2eid|tie2eid|hash_route|token_to_expert)", re.I)
HASH_CONFIG_KEYS = ("n_hash_layers", "num_hash_layers", "hash_layers", "hash_layer_ids")
GROUP_CONFIG_KEYS = ("n_group", "topk_group", "n_expert_groups")

COMPONENT_RULES: list[tuple[str, str]] = [
    (r"^(vision|aligner|image_)", "vision"),
    (r"^mtp\.\d+\.ffn\.experts\.", "dspark_routed_experts"),
    (r"^mtp\.", "dspark_other"),
    (r"\.engram\.embed\.", "engram_tables"),
    (r"\.engram\.", "engram_proj"),
    (r"\.ffn\.experts\.", "routed_experts"),
    (r"\.ffn\.shared_experts\.", "shared_experts"),
    (r"\.ffn\.gate\.", "router"),
]


class PruneError(ValueError):
    """The checkpoint or keep file cannot be pruned exactly; the message says why."""


def component(name: str) -> str:
    for pat, comp in COMPONENT_RULES:
        if re.search(pat, name):
            return comp
    return "other"


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path: str | Path, chunk: int = 16 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while blk := f.read(chunk):
            h.update(blk)
    return h.hexdigest()


# ============================================================================ keep sets


@dataclass(frozen=True)
class KeepSpec:
    """Kept original expert ids per pruned prefix ("layers.L" or "mtp.S"), sorted ascending."""

    keep: dict[str, tuple[int, ...]]
    n_source: dict[str, int] = field(default_factory=dict)  # filled by plan(): source expert count

    @staticmethod
    def from_lists(layers: dict, mtp: dict | None = None) -> KeepSpec:
        out: dict[str, tuple[int, ...]] = {}
        for src, pre in ((layers, "layers"), (mtp or {}, "mtp")):
            for k, ids in src.items():
                key = k if str(k).startswith(pre + ".") else f"{pre}.{int(k)}"
                lst = [int(i) for i in ids]
                if len(set(lst)) != len(lst):
                    raise PruneError(f"{key}: duplicate expert ids in keep list")
                out[key] = tuple(sorted(lst))
        return KeepSpec(dict(sorted(out.items(), key=lambda kv: _prefix_sort_key(kv[0]))))

    def canonical_json(self) -> str:
        return json.dumps({"format": KEEPSET_FORMAT, "keep": {k: list(v) for k, v in self.keep.items()}},
                          sort_keys=True, separators=(",", ":"))

    def fingerprint(self) -> str:
        """sha256 of the canonical per-layer kept-id list (order-free input, sorted ids, sorted keys)."""
        return sha256_bytes(self.canonical_json().encode())

    def counts(self) -> dict[str, int]:
        return {k: len(v) for k, v in self.keep.items()}

    def new_id(self, prefix: str) -> dict[int, int]:
        return {old: new for new, old in enumerate(self.keep[prefix])}


def _prefix_sort_key(p: str) -> tuple[int, int]:
    kind, idx = p.split(".")
    return (0 if kind == "layers" else 1, int(idx))


def load_keep_file(path: str | Path, name: str | None = None) -> KeepSpec:
    """Read a keep file.

    JSON forms: {"layers": {"0": [ids...], ...}, "mtp": {"0": [...]}} or {"layers.0": [...], ...}.
    Torch form (.pt/.pth): a [n_layers, n_experts] bool mask, or a dict of such masks (select one
    with ``name``; a top-level "keep" dict is searched too). Masks describe backbone layers only.
    """
    p = Path(path)
    if p.suffix in (".pt", ".pth"):
        import torch  # optional dependency, only for mask files

        obj = torch.load(p, map_location="cpu", weights_only=True)
        if isinstance(obj, dict) and "keep" in obj and isinstance(obj["keep"], dict):
            obj = obj["keep"]
        if isinstance(obj, dict):
            if name is None or name not in obj:
                raise PruneError(f"{p}: choose a expert-subset with --keep-name (available: {sorted(obj)})")
            obj = obj[name]
        if not (hasattr(obj, "dtype") and obj.dtype == torch.bool and obj.dim() == 2):
            raise PruneError(f"{p}: expected a [n_layers, n_experts] bool mask")
        return KeepSpec.from_lists({str(L): obj[L].nonzero().flatten().tolist() for L in range(obj.shape[0])})
    d = json.loads(p.read_text())
    if name is not None:
        d = d[name]
    if "layers" in d and isinstance(d["layers"], dict):
        return KeepSpec.from_lists(d["layers"], d.get("mtp"))
    return KeepSpec.from_lists({k: v for k, v in d.items() if k.startswith("layers.")},
                               {k: v for k, v in d.items() if k.startswith("mtp.")})


def keep_from_ranking(rank_order: dict[int, list[int]], retention: float | dict[int, float],
                      multiple: int = 1, n_experts: int = 384) -> KeepSpec:
    """Kept set per layer = the first n_L ids of that layer's ranking (most important first).

    n_L = round(retention_L * n_experts) rounded to the nearest ``multiple`` (e.g. a tensor-parallel
    degree; ``inference/model.py:L865`` requires n_routed_experts % world_size == 0)."""
    out = {}
    for L, order in sorted(rank_order.items()):
        r = retention[L] if isinstance(retention, dict) else retention
        n = round(r * n_experts / multiple) * multiple
        n = max(multiple, min(n_experts, n))
        if len(set(order)) != len(order) or len(order) < n:
            raise PruneError(f"layer {L}: ranking must list >= {n} distinct ids")
        out[str(L)] = order[:n]
    return KeepSpec.from_lists(out)


# ============================================================================ sources


class Source:
    """A safetensors checkpoint: index weight map, per-shard headers, byte-range reads."""

    def weight_map(self) -> dict[str, str]:
        raise NotImplementedError

    def read(self, shard: str, start: int, end: int) -> bytes:
        """Bytes [start, end) of a shard file (absolute file offsets)."""
        raise NotImplementedError

    def read_json(self, relpath: str) -> dict | None:
        raise NotImplementedError

    _headers: dict

    def header(self, shard: str) -> tuple[int, dict, dict]:
        """(data section start, {tensor: meta}, __metadata__)."""
        if not hasattr(self, "_headers"):
            self._headers = {}
        if shard not in self._headers:
            (n,) = struct.unpack("<Q", self.read(shard, 0, 8))
            h = json.loads(self.read(shard, 8, 8 + n))
            meta = h.pop("__metadata__", {}) or {}
            self._headers[shard] = (8 + n, h, meta)
        return self._headers[shard]

    def shards(self) -> list[str]:
        return sorted(set(self.weight_map().values()))

    def iter_range(self, shard: str, start: int, end: int, chunk: int) -> Iterator[bytes]:
        for s in range(start, end, chunk):
            yield self.read(shard, s, min(end, s + chunk))


class LocalSource(Source):
    def __init__(self, root: str | Path):
        self.root = Path(root)

    def weight_map(self) -> dict[str, str]:
        idx = self.root / "model.safetensors.index.json"
        if idx.exists():
            return json.loads(idx.read_text())["weight_map"]
        wm = {}
        for f in sorted(self.root.glob("*.safetensors")):
            _, h, _ = self.header(f.name)
            wm.update({n: f.name for n in h})
        return wm

    def read(self, shard: str, start: int, end: int) -> bytes:
        with open(self.root / shard, "rb") as f:
            f.seek(start)
            b = f.read(end - start)
        if len(b) != end - start:
            raise OSError(f"short read {shard} [{start}, {end})")
        return b

    def read_json(self, relpath: str) -> dict | None:
        p = self.root / relpath
        return json.loads(p.read_text()) if p.exists() else None


class HubSource(Source):
    """HTTP range reads of a pinned Hugging Face revision (no full-file downloads).

    ``read_range`` may be injected (e.g. a pooled persistent-connection client); the default uses
    urllib, honouring HTTPS_PROXY and SSL_CERT_FILE from the environment. Only public identifiers
    (repo id, revision, file names) are sent."""

    def __init__(self, repo: str, revision: str, endpoint: str = "https://huggingface.co",
                 read_range: Callable[[str, int, int], bytes] | None = None, workers: int = 16,
                 chunk: int = 16 << 20, user_agent: str = "edgecoder-prune/1.0"):
        if not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise PruneError("HubSource needs a full 40-hex commit revision (pinned, reproducible)")
        self.repo, self.rev, self.endpoint = repo, revision, endpoint
        self._rr = read_range
        self.workers, self.chunk, self.ua = workers, chunk, user_agent
        self._wm: dict | None = None
        self._pool = cf.ThreadPoolExecutor(workers)
        self.bytes_read = 0
        self._lock = threading.Lock()

    def url(self, fname: str) -> str:
        return f"{self.endpoint}/{self.repo}/resolve/{self.rev}/{fname}"

    def _get(self, fname: str, start: int, end: int) -> bytes:
        if self._rr is not None:
            b = self._rr(fname, start, end)
        else:
            req = urllib.request.Request(self.url(fname), headers={"User-Agent": self.ua,
                                                                   "Range": f"bytes={start}-{end - 1}"})
            for attempt in range(5):
                try:
                    with urllib.request.urlopen(req, timeout=180) as r:
                        if r.status != 206:
                            raise OSError(f"server ignored Range (HTTP {r.status})")
                        b = r.read()
                    break
                except OSError:
                    if attempt == 4:
                        raise
                    time.sleep(1.0 + attempt)
        if len(b) != end - start:
            raise OSError(f"short range read {fname} [{start}, {end}): {len(b)} B")
        with self._lock:
            self.bytes_read += len(b)
        return b

    def read(self, shard: str, start: int, end: int) -> bytes:
        n = end - start
        if n <= self.chunk:
            return self._get(shard, start, end)
        parts = [(s, min(end, s + self.chunk)) for s in range(start, end, self.chunk)]
        return b"".join(self._pool.map(lambda se: self._get(shard, se[0], se[1]), parts))

    def iter_range(self, shard: str, start: int, end: int, chunk: int) -> Iterator[bytes]:
        # parallel fetch with bounded look-ahead (memory <= workers x chunk)
        parts = [(s, min(end, s + chunk)) for s in range(start, end, chunk)]
        win = max(1, self.workers)
        futs: list = []
        for se in parts:
            futs.append(self._pool.submit(self.read, shard, se[0], se[1]))
            if len(futs) >= win:
                yield futs.pop(0).result()
        for f in futs:
            yield f.result()

    def weight_map(self) -> dict[str, str]:
        if self._wm is None:
            self._wm = self.read_json("model.safetensors.index.json")["weight_map"]
        return self._wm

    def read_json(self, relpath: str) -> dict | None:
        req = urllib.request.Request(self.url(relpath), headers={"User-Agent": self.ua})
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            raise


# ============================================================================ plan


@dataclass
class TensorPlan:
    out_name: str
    kind: str                      # copy | expert | rows | pad_expert | pad_rows
    dtype: str
    shape: list[int]
    nbytes: int
    src_name: str | None = None
    src_shard: str | None = None
    src_start: int = 0             # absolute file offsets of the source tensor
    src_end: int = 0
    rows: list[int] | None = None  # kind == rows: source rows, in output order
    pad_rows: int = 0              # rows / pad_rows: rows appended after the kept rows
    pad_fill: str = "zero"         # zero | neg_inf (F32) | e8m0_one
    component: str = "other"
    data: bytes | None = None      # kind == literal: the exact output bytes

    def as_dict(self) -> dict:
        d = {k: getattr(self, k) for k in ("out_name", "kind", "dtype", "shape", "nbytes", "src_name",
                                            "src_shard", "component")}
        if self.rows is not None:
            d["rows"] = "keep" if self.pad_rows == 0 else f"keep+pad{self.pad_rows}"
        return d


@dataclass
class ShardPlan:
    name: str
    tensors: list[TensorPlan]
    metadata: dict
    sidecar: bool = False          # not part of the model: excluded from the index and from model totals

    def header_bytes(self) -> bytes:
        h: dict = {}
        if self.metadata:
            h["__metadata__"] = self.metadata
        off = 0
        for t in self.tensors:
            h[t.out_name] = {"dtype": t.dtype, "shape": t.shape, "data_offsets": [off, off + t.nbytes]}
            off += t.nbytes
        js = json.dumps(h, separators=(",", ":")).encode()
        js += b" " * ((8 - len(js) % 8) % 8)  # safetensors pads the header to 8-byte alignment
        return struct.pack("<Q", len(js)) + js

    def data_bytes(self) -> int:
        return sum(t.nbytes for t in self.tensors)

    def file_bytes(self) -> int:
        return len(self.header_bytes()) + self.data_bytes()


@dataclass
class BuildOptions:
    nonuniform: str = "count"      # count | pad
    drop_vision: bool = False      # vision.*, aligner.*, image_* and gate.bias_vl
    drop_dspark: bool = False      # mtp.*
    tp_multiple: int = 1           # kept count per layer must be a multiple of this
    allow_mtp_unpruned: bool = True
    keep_full_router: bool = False  # sidecar router_full.safetensors: unpruned gate rows/biases + kept ids


ROUTER_SIDECAR = "router_full.safetensors"


@dataclass
class BuildPlan:
    shards: list[ShardPlan]
    keep: KeepSpec
    options: BuildOptions
    config_changes: dict
    dropped: dict[str, int]        # component -> dropped bytes
    dropped_count: int
    source_total_bytes: int

    def model_shards(self) -> list[ShardPlan]:
        return [s for s in self.shards if not s.sidecar]

    def weight_map(self) -> dict[str, str]:
        """Model tensors only (the safetensors index); sidecars are listed in the manifest."""
        return {t.out_name: s.name for s in self.model_shards() for t in s.tensors}

    def tensor(self, out_name: str) -> TensorPlan:
        if not hasattr(self, "_by_name"):
            self._by_name = {t.out_name: t for s in self.shards for t in s.tensors}
        return self._by_name[out_name]

    def bytes_by_component(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for s in self.model_shards():
            for t in s.tensors:
                out[t.component] = out.get(t.component, 0) + t.nbytes
        return dict(sorted(out.items()))

    def total_tensor_bytes(self) -> int:
        return sum(s.data_bytes() for s in self.model_shards())

    def total_file_bytes(self) -> int:
        return sum(s.file_bytes() for s in self.model_shards())

    def sidecar_file_bytes(self) -> int:
        return sum(s.file_bytes() for s in self.shards if s.sidecar)


def _text_config(cfg: dict) -> dict:
    return cfg.get("text_config", cfg)


def check_routing_supported(cfg: dict | None, names: Iterable[str]) -> None:
    """Refuse routing schemes that cannot be pruned by slicing a learned gate."""
    tc = _text_config(cfg or {})
    for k in HASH_CONFIG_KEYS:
        if tc.get(k):
            raise PruneError(f"config.{k}={tc[k]!r}: hash/token-id routed layers present; their expert ids "
                             "come from a lookup table, not a learned gate. Pruning them needs a table remap "
                             "and a policy for tokens mapped to removed experts. Refusing.")
    for k in GROUP_CONFIG_KEYS:
        v = tc.get(k)
        if v not in (None, 0, 1):
            raise PruneError(f"config.{k}={v!r}: group-limited routing; removing experts changes group sizes "
                             "and group scores. Refusing (needs a group-aware keep file and remap).")
    bad = [n for n in names if HASH_ROUTING_RE.search(n)]
    if bad:
        raise PruneError(f"hash/token-id routing tensors present (e.g. {bad[0]}); refusing to prune")


def plan(source: Source, keep: KeepSpec, options: BuildOptions | None = None,
         config: dict | None = None) -> BuildPlan:
    """Header-only build plan: every output tensor, its source bytes and its output placement."""
    opt = options or BuildOptions()
    if opt.nonuniform not in ("count", "pad"):
        raise PruneError("nonuniform must be 'count' or 'pad'")
    wm = source.weight_map()
    cfg = config if config is not None else (source.read_json("config.json") or {})
    tc = _text_config(cfg)
    check_routing_supported(cfg, wm)

    # --- source expert inventory per prefix
    experts: dict[str, set[int]] = {}
    gates: dict[str, set[str]] = {}
    for n in wm:
        m = EXPERT_RE.match(n)
        if m:
            if m["rest"] not in EXPERT_PARTS:
                raise PruneError(f"unknown per-expert tensor {n}")
            experts.setdefault(m["prefix"], set()).add(int(m["eid"]))
        g = GATE_RE.match(n)
        if g:
            gates.setdefault(g["prefix"], set()).add(g["part"])
    n_source = {p: max(s) + 1 for p, s in experts.items()}
    for p, s in experts.items():
        if len(s) != n_source[p]:
            raise PruneError(f"{p}: source expert ids are not contiguous 0..{n_source[p] - 1}")

    backbone = sorted((p for p in experts if p.startswith("layers.")), key=_prefix_sort_key)
    missing = [p for p in backbone if p not in keep.keep]
    if missing:
        raise PruneError(f"keep file has no entry for {len(missing)} backbone MoE layers (e.g. {missing[0]}); "
                         "list every layer (all ids for an unpruned layer)")
    topk_for = {}
    for p in keep.keep:
        if p not in experts:
            raise PruneError(f"keep file names {p}, which has no routed experts in the source")
        if "weight" not in gates.get(p, set()) or "bias" not in gates.get(p, set()):
            raise PruneError(f"{p}: no learned gate (ffn.gate.weight/bias); non-learned routing cannot be "
                             "pruned by slicing. Refusing.")
        ids = keep.keep[p]
        if ids and (ids[0] < 0 or ids[-1] >= n_source[p]):
            raise PruneError(f"{p}: kept ids must lie in [0, {n_source[p]})")
        k = int(tc.get("dspark_num_experts_per_tok") or 0) if p.startswith("mtp.") else 0
        k = k or int(tc.get("num_experts_per_tok") or tc.get("n_activated_experts") or 1)
        topk_for[p] = k
        if len(ids) < k:
            raise PruneError(f"{p}: keeps {len(ids)} experts < top-k {k}")
        if opt.tp_multiple > 1 and len(ids) % opt.tp_multiple:
            raise PruneError(f"{p}: kept count {len(ids)} not a multiple of {opt.tp_multiple} "
                             "(expert-parallel split needs E % world_size == 0)")
    keep = KeepSpec(keep.keep, {p: n_source[p] for p in keep.keep})

    # --- target count per prefix (pad mode pads to the group maximum)
    def group(p):
        return "mtp" if p.startswith("mtp.") else "layers"

    gmax = {}
    for p, ids in keep.keep.items():
        gmax[group(p)] = max(gmax.get(group(p), 0), len(ids))
    target = {p: (gmax[group(p)] if opt.nonuniform == "pad" else len(ids)) for p, ids in keep.keep.items()}
    new_ids = {p: keep.new_id(p) for p in keep.keep}

    # --- per shard
    shards: list[ShardPlan] = []
    dropped: dict[str, int] = {}
    n_dropped = 0
    src_total = 0
    template_expert: dict[str, dict[str, tuple[str, list[int]]]] = {}
    padded: set[str] = set()
    full_router: list[TensorPlan] = []
    for shard in source.shards():
        base, hdr, meta = source.header(shard)
        items = sorted(hdr.items(), key=lambda kv: kv[1]["data_offsets"][0])
        out: list[TensorPlan] = []
        for n, m in items:
            a, b = m["data_offsets"]
            src_total += b - a
            if wm.get(n) != shard:
                raise PruneError(f"{n}: header of {shard} disagrees with the index weight map")
            comp = component(n)
            nbytes = b - a
            exp_nb = math.prod(m["shape"]) * DTYPE_SIZE[m["dtype"]] if m["shape"] else DTYPE_SIZE[m["dtype"]]
            if exp_nb != nbytes:
                raise PruneError(f"{n}: header byte length {nbytes} != shape x dtype {exp_nb}")

            def drop(comp=comp, nbytes=nbytes):
                nonlocal n_dropped
                dropped[comp] = dropped.get(comp, 0) + nbytes
                n_dropped += 1

            if opt.drop_vision and (comp == "vision" or n.endswith(".gate.bias_vl")):
                drop()
                continue
            if opt.drop_dspark and n.startswith("mtp."):
                drop()
                continue
            common = dict(dtype=m["dtype"], src_name=n, src_shard=shard, src_start=base + a, src_end=base + b,
                          component=comp)
            em = EXPERT_RE.match(n)
            if em and em["prefix"] in keep.keep:
                p = em["prefix"]
                old = int(em["eid"])
                template_expert.setdefault(p, {})[em["rest"]] = (m["dtype"], list(m["shape"]))
                if old not in new_ids[p]:
                    drop()
                    continue
                out.append(TensorPlan(out_name=f"{p}.ffn.experts.{new_ids[p][old]}.{em['rest']}", kind="expert",
                                      shape=list(m["shape"]), nbytes=nbytes, **common))
                continue
            gm = GATE_RE.match(n)
            if gm and gm["prefix"] in keep.keep:
                p = gm["prefix"]
                if not m["shape"] or m["shape"][0] != n_source[p]:
                    raise PruneError(f"{n}: dim 0 is {m['shape'][:1]}, expected {n_source[p]} experts")
                rows = list(keep.keep[p])
                pad = target[p] - len(rows)
                shape = [target[p], *m["shape"][1:]]
                fill = "neg_inf" if gm["part"] in ("bias", "bias_vl") else "zero"
                if fill == "neg_inf" and m["dtype"] != "F32":
                    raise PruneError(f"{n}: pad mode needs an F32 bias to hold -inf (got {m['dtype']})")
                out.append(TensorPlan(out_name=n, kind="rows", shape=shape,
                                      nbytes=math.prod(shape) * DTYPE_SIZE[m["dtype"]], rows=rows, pad_rows=pad,
                                      pad_fill=fill, **common))
                if opt.keep_full_router:  # unpruned copy for the sidecar (metadata, not loaded as model)
                    full_router.append(TensorPlan(out_name=f"{p}.ffn.gate.full_{gm['part']}", kind="copy",
                                                  shape=list(m["shape"]), nbytes=nbytes,
                                                  **{**common, "component": "router_full"}))
                continue
            fm = FFN_RE.match(n)
            if fm and fm["prefix"] in keep.keep and not fm["rest"].startswith("shared_experts."):
                raise PruneError(f"{n}: unrecognised tensor in a pruned MoE block (could be expert-indexed); "
                                 "refusing rather than copying it unchanged")
            out.append(TensorPlan(out_name=n, kind="copy", shape=list(m["shape"]), nbytes=nbytes, **common))
        # pad experts go at the end of the shard that holds the layer's experts
        if opt.nonuniform == "pad":
            for p in sorted({EXPERT_RE.match(t.out_name)["prefix"] for t in out if t.kind == "expert"} - padded,
                            key=_prefix_sort_key):
                padded.add(p)
                for j in range(len(keep.keep[p]), target[p]):
                    for rest in EXPERT_PARTS:
                        dt, shp = template_expert[p][rest]
                        out.append(TensorPlan(out_name=f"{p}.ffn.experts.{j}.{rest}", kind="pad_expert", dtype=dt,
                                              shape=shp, nbytes=math.prod(shp) * DTYPE_SIZE[dt],
                                              pad_fill="e8m0_one" if rest.endswith("scale") else "zero",
                                              component=component(f"{p}.ffn.experts.0.{rest}")))
        if out:
            md = dict(meta)
            md.update({"edgecoder_builder": BUILDER_VERSION, "edgecoder_keepset_sha256": keep.fingerprint()})
            shards.append(ShardPlan(shard, out, md))
    if opt.keep_full_router:
        # kept_ids[new] = original id: maps the pruned router's indices back into the full router's rows
        for p in sorted(keep.keep, key=_prefix_sort_key):
            ids = keep.keep[p]
            full_router.append(TensorPlan(out_name=f"{p}.ffn.gate.kept_ids", kind="literal", dtype="I32",
                                          shape=[len(ids)], nbytes=4 * len(ids), component="router_full",
                                          data=struct.pack(f"<{len(ids)}i", *ids)))
        full_router.sort(key=lambda t: (_prefix_sort_key(t.out_name.split(".ffn.")[0]), t.out_name))
        shards.append(ShardPlan(ROUTER_SIDECAR, full_router,
                                {"edgecoder_builder": BUILDER_VERSION, "edgecoder_keepset_sha256": keep.fingerprint(),
                                 "edgecoder_role": "full unpruned router (metadata; not part of the model)"},
                                sidecar=True))
    # --- config changes
    bb = [len(keep.keep[p]) for p in backbone]
    changes: dict = {}
    if bb:
        uniform = len(set(bb)) == 1
        changes["n_routed_experts"] = max(bb)
        if not uniform and opt.nonuniform == "count":
            changes["n_routed_experts_per_layer"] = [len(keep.keep[p]) for p in backbone]
    mtp_k = [len(keep.keep[p]) for p in keep.keep if p.startswith("mtp.")]
    if mtp_k:
        changes["dspark_n_routed_experts"] = max(mtp_k)
        if len(set(mtp_k)) > 1 and opt.nonuniform == "count":
            changes["dspark_n_routed_experts_per_layer"] = mtp_k
    return BuildPlan(shards, keep, opt, changes, dropped, n_dropped, src_total)


# ============================================================================ rendering


def _pad_chunk(t: TensorPlan, nbytes: int) -> bytes:
    if t.pad_fill == "zero":
        return bytes(nbytes)
    if t.pad_fill == "e8m0_one":
        return b"\x7f" * nbytes  # E8M0 exponent 127 = 2**0 (scale of a zero expert; value irrelevant)
    if t.pad_fill == "neg_inf":
        return struct.pack("<f", float("-inf")) * (nbytes // 4)
    raise ValueError(t.pad_fill)


def iter_tensor_bytes(t: TensorPlan, source: Source, chunk: int = 64 << 20) -> Iterator[bytes]:
    """The exact output bytes of one planned tensor (shared by the writer and by verification)."""
    if t.kind in ("copy", "expert"):
        yield from source.iter_range(t.src_shard, t.src_start, t.src_end, chunk)
    elif t.kind == "rows":
        row_b = t.nbytes // t.shape[0]
        raw = source.read(t.src_shard, t.src_start, t.src_end)
        if len(raw) != t.src_end - t.src_start:
            raise OSError("short read")
        yield b"".join(raw[r * row_b:(r + 1) * row_b] for r in t.rows)
        if t.pad_rows:
            yield _pad_chunk(t, t.pad_rows * row_b)
    elif t.kind == "pad_expert":
        yield _pad_chunk(t, t.nbytes)
    elif t.kind == "literal":
        yield t.data
    else:
        raise ValueError(t.kind)


def tensor_bytes(t: TensorPlan, source: Source) -> bytes:
    return b"".join(iter_tensor_bytes(t, source))


# ============================================================================ writing


@dataclass
class ShardResult:
    name: str
    file_bytes: int
    sha256: str
    tensors: dict[str, dict]
    skipped: bool = False


def _atomic_write(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def write_shard(sp: ShardPlan, source: Source, out_dir: Path | None, chunk: int = 64 << 20,
                tensor_filter: Callable[[TensorPlan], bool] | None = None,
                log: Callable[[str], None] = lambda s: None) -> ShardResult:
    """Stream one output shard. out_dir None = hash only (no file). A tensor_filter writes a valid
    safetensors file holding only the selected tensors (verification on small disks)."""
    if tensor_filter is not None:
        sp = ShardPlan(sp.name, [t for t in sp.tensors if tensor_filter(t)], sp.metadata)
    header = sp.header_bytes()
    fh = hashlib.sha256(header)
    tens: dict[str, dict] = {}
    f = None
    tmp = None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        tmp = out_dir / (sp.name + ".partial")
        f = open(tmp, "wb")  # noqa: SIM115 (closed in finally; renamed only after fsync)
        f.write(header)
    t0 = time.time()
    done = 0
    try:
        for t in sp.tensors:
            th = hashlib.sha256()
            n = 0
            for blk in iter_tensor_bytes(t, source, chunk):
                th.update(blk)
                fh.update(blk)
                n += len(blk)
                if f is not None:
                    f.write(blk)
            if n != t.nbytes:
                raise OSError(f"{t.out_name}: wrote {n} B, planned {t.nbytes} B")
            tens[t.out_name] = {"sha256": th.hexdigest(), "nbytes": n, "dtype": t.dtype, "shape": t.shape,
                                "src": t.src_name, "kind": t.kind}
            done += n
        if f is not None:
            f.flush()
            os.fsync(f.fileno())
            f.close()
            f = None
            os.replace(tmp, out_dir / sp.name)
    finally:
        if f is not None:
            f.close()
    log(f"{sp.name}: {len(sp.tensors)} tensors, {done / 2**30:.2f} GiB in {time.time() - t0:.0f}s")
    return ShardResult(sp.name, len(header) + done, fh.hexdigest(), tens)


def _marker_path(out_dir: Path, shard: str) -> Path:
    return out_dir / ".done" / (shard + ".json")


def build(bp: BuildPlan, source: Source, out_dir: str | Path, *, shards: Iterable[str] | None = None,
          verify_existing: bool = False, chunk: int = 64 << 20, provenance: dict | None = None,
          log: Callable[[str], None] = print, min_free_bytes: int = 0) -> dict:
    """Write (or resume) the pruned checkpoint into out_dir, then index, config and manifest.

    A shard is skipped when its done-marker exists, the file size matches the plan and (with
    verify_existing) its sha256 matches the marker. Markers are written atomically after the shard
    file is renamed into place, so an interrupted run never leaves a marker for a partial file."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / ".done").mkdir(exist_ok=True)
    want = set(shards) if shards is not None else None
    results: dict[str, dict] = {}
    for sp in bp.shards:
        if want is not None and sp.name not in want:
            continue
        mk = _marker_path(out, sp.name)
        fp = out / sp.name
        if mk.exists() and fp.exists():
            rec = json.loads(mk.read_text())
            ok = rec.get("file_bytes") == sp.file_bytes() == fp.stat().st_size and \
                rec.get("header_sha256") == sha256_bytes(sp.header_bytes())
            if ok and verify_existing:
                ok = sha256_file(fp) == rec["sha256"]
            if ok:
                log(f"{sp.name}: done-marker valid, skipping")
                results[sp.name] = rec
                continue
            log(f"{sp.name}: stale marker, rebuilding")
        need = sp.file_bytes()
        free = os.statvfs(out).f_bavail * os.statvfs(out).f_frsize
        if free - need < min_free_bytes:
            raise PruneError(f"{sp.name}: needs {need / 2**30:.2f} GiB, only {free / 2**30:.2f} GiB free "
                             f"(floor {min_free_bytes / 2**30:.2f} GiB)")
        r = write_shard(sp, source, out, chunk=chunk, log=log)
        rec = {"shard": sp.name, "file_bytes": r.file_bytes, "sha256": r.sha256,
               "header_sha256": sha256_bytes(sp.header_bytes()), "tensors": r.tensors,
               "keepset_sha256": bp.keep.fingerprint(), "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        _atomic_write(mk, json.dumps(rec, indent=1).encode())
        results[sp.name] = rec
    complete = all(_marker_path(out, sp.name).exists() for sp in bp.shards)
    write_metadata(bp, source, out, provenance or {}, complete=complete)
    return {"shards_done": sorted(results), "complete": complete}


# ============================================================================ config, index, manifest


def pruned_configs(bp: BuildPlan, source: Source) -> dict[str, dict]:
    """Updated HF config.json and, when present, inference/config.json (reference ModelArgs)."""
    out = {}
    ch = bp.config_changes
    hf = source.read_json("config.json")
    if hf is not None:
        tc = _text_config(hf)
        for k, v in ch.items():
            tc[k] = v
        if bp.options.drop_vision:
            hf.pop("vision_config", None)
        if bp.options.drop_dspark:
            tc["num_nextn_predict_layers"] = 0
            tc["dspark_block_size"] = 0
        out["config.json"] = hf
    inf = source.read_json("inference/config.json")
    if inf is not None:
        for k, v in ch.items():
            inf[k] = v
        if bp.options.drop_vision:
            inf["vision_n_layers"] = 0
        if bp.options.drop_dspark:
            inf["dspark_block_size"] = 0
        out["inference/config.json"] = inf
    return out


def manifest(bp: BuildPlan, out_dir: Path | None, provenance: dict, complete: bool) -> dict:
    per_shard = {}
    for sp in bp.shards:
        rec = None
        if out_dir is not None and _marker_path(out_dir, sp.name).exists():
            rec = json.loads(_marker_path(out_dir, sp.name).read_text())
        per_shard[sp.name] = {
            "file_bytes": sp.file_bytes(), "sha256": rec["sha256"] if rec else None, "sidecar": sp.sidecar,
            "tensors": [{**t.as_dict(), "sha256": (rec["tensors"][t.out_name]["sha256"] if rec else None)}
                        for t in sp.tensors]}
    return {
        "builder": {"module": "edgecoder.flagship.prune_checkpoint", "version": BUILDER_VERSION, **provenance},
        "keepset": {"format": KEEPSET_FORMAT, "sha256": bp.keep.fingerprint(), "counts": bp.keep.counts(),
                    "source_counts": bp.keep.n_source},
        "options": bp.options.__dict__,
        "config_changes": bp.config_changes,
        "complete": complete,
        "totals": {"tensor_bytes": bp.total_tensor_bytes(), "file_bytes": bp.total_file_bytes(),
                   "source_tensor_bytes": bp.source_total_bytes, "by_component": bp.bytes_by_component(),
                   "dropped_by_component": bp.dropped, "dropped_tensors": bp.dropped_count,
                   "sidecar_file_bytes": bp.sidecar_file_bytes()},
        "sidecars": {s.name: "full unpruned router + kept_ids (metadata; not in the index, never loaded "
                     "as model weights)" for s in bp.shards if s.sidecar},
        "shards": per_shard,
    }


def write_metadata(bp: BuildPlan, source: Source, out: Path, provenance: dict, complete: bool) -> None:
    idx = {"metadata": {"total_size": bp.total_tensor_bytes()}, "weight_map": dict(sorted(bp.weight_map().items()))}
    _atomic_write(out / "model.safetensors.index.json", json.dumps(idx, indent=2).encode())
    for rel, cfg in pruned_configs(bp, source).items():
        p = out / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        _atomic_write(p, json.dumps(cfg, indent=4).encode())
    (out / "keepset.json").write_text(bp.keep.canonical_json())
    _atomic_write(out / "prune_manifest.json", json.dumps(manifest(bp, out, provenance, complete), indent=1).encode())


def size_report(bp: BuildPlan) -> dict:
    by = bp.bytes_by_component()
    experts = by.get("routed_experts", 0)
    engram = by.get("engram_tables", 0)
    total = bp.total_tensor_bytes()
    return {"total_tensor_bytes": total, "total_file_bytes": bp.total_file_bytes(), "routed_experts": experts,
            "engram_tables": engram, "other": total - experts - engram, "by_component": by,
            "sidecar_file_bytes": bp.sidecar_file_bytes(), "kept_per_layer": bp.keep.counts()}
