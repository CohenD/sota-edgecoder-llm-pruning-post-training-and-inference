"""Exact checkpoint inventory from safetensors headers fetched with HTTP range requests.

Why: memory/bandwidth planning must use the *actual* stored dtypes and shapes of a pinned
revision, not parameter counts from a model card. A safetensors file starts with an 8-byte
little-endian header length followed by a JSON header listing every tensor's dtype, shape
and byte offsets, so two small range requests per shard give the complete inventory of a
multi-hundred-GB checkpoint without downloading any weights.

Usage:
    python -m edgecoder.arch.inventory deepseek-ai/DeepSeek-V4.1-Flash-1214 \
        --revision 1589ebaad349c28fa53ee02584ff0b48c1728522 --out artifacts/inventory.json
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import re
import struct
import sys
import urllib.request
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

HF_ENDPOINT = "https://huggingface.co"

# (regex, category). First match wins. Covers DeepSeek-V4.x naming plus common HF MoE naming
# (Qwen*-MoE, OLMoE, Mixtral, DeepSeek-V2/V3) so the same tool works across families.
DEFAULT_RULES: list[tuple[str, str]] = [
    (r"^(vision|visual|aligner|image_|mm_projector|multi_modal)", "vision"),
    (r"^(mtp|model\.mtp)\..*\.experts\.\d+\.", "mtp_routed_experts"),
    (r"^(mtp|model\.mtp)\.", "mtp_other"),
    (r"\.engram\.embed\.", "engram_tables"),
    (r"\.engram\.", "engram_proj"),
    (r"(\.mlp|\.ffn|\.block_sparse_moe)\.(experts)\.(\d+\.)?(w[123]|gate_proj|up_proj|down_proj|gate_up_proj)", "routed_experts"),
    (r"(\.mlp|\.ffn|\.block_sparse_moe)\.experts\.", "routed_experts"),
    (r"(\.mlp|\.ffn)\.shared_expert", "shared_experts"),
    (r"(\.mlp|\.ffn|\.block_sparse_moe)\.(gate|router)\.", "router"),
    (r"\.mlp\.(gate_proj|up_proj|down_proj)\.", "dense_mlp"),
    (r"\.(attn|self_attn)\..*indexer", "attn_indexer"),
    (r"\.(attn|self_attn)\..*compressor", "attn_compressor"),
    (r"\.(attn|self_attn)\.", "attn_core"),
    (r"\.hc_", "hyperconn"),
    (r"(^|\.)(embed|embed_tokens|wte)\.", "embed"),
    (r"^(head|lm_head)\.", "lm_head"),
    (r"norm", "norms"),
]

_LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")
_EXPERT_RE = re.compile(r"\.experts\.(\d+)\.")


def _url(repo: str, revision: str, filename: str) -> str:
    return f"{HF_ENDPOINT}/{repo}/resolve/{revision}/{filename}"


def _get(url: str, byte_range: tuple[int, int] | None = None, timeout: float = 120.0) -> bytes:
    headers = {"User-Agent": "edgecoder-inventory/0.1"}
    if byte_range is not None:
        headers["Range"] = f"bytes={byte_range[0]}-{byte_range[1]}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def fetch_json(repo: str, revision: str, filename: str) -> dict:
    return json.loads(_get(_url(repo, revision, filename)))


def fetch_safetensors_header(repo: str, revision: str, shard: str) -> dict:
    url = _url(repo, revision, shard)
    (n,) = struct.unpack("<Q", _get(url, (0, 7)))
    header = json.loads(_get(url, (8, 8 + n - 1)))
    header.pop("__metadata__", None)
    return header


@dataclass
class TensorInfo:
    name: str
    dtype: str
    shape: list[int]
    nbytes: int
    shard: str


@dataclass
class Inventory:
    repo: str
    revision: str
    tensors: dict[str, TensorInfo] = field(default_factory=dict)

    # ---- construction -------------------------------------------------------------------
    @classmethod
    def fetch(cls, repo: str, revision: str, workers: int = 6) -> Inventory:
        try:
            index = fetch_json(repo, revision, "model.safetensors.index.json")
            shards = sorted(set(index["weight_map"].values()))
        except Exception:  # single-file checkpoints have no index
            shards = ["model.safetensors"]
        inv = cls(repo=repo, revision=revision)
        with cf.ThreadPoolExecutor(workers) as ex:
            for shard, header in zip(shards, ex.map(lambda s: fetch_safetensors_header(repo, revision, s), shards), strict=True):
                for name, meta in header.items():
                    start, end = meta["data_offsets"]
                    inv.tensors[name] = TensorInfo(name, meta["dtype"], meta["shape"], end - start, shard)
        return inv

    @classmethod
    def load(cls, path: str | Path) -> Inventory:
        d = json.loads(Path(path).read_text())
        inv = cls(repo=d["repo"], revision=d["revision"])
        for name, t in d["tensors"].items():
            inv.tensors[name] = TensorInfo(name=name, **t)
        return inv

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(
            json.dumps(
                {
                    "repo": self.repo,
                    "revision": self.revision,
                    "tensors": {
                        n: {"dtype": t.dtype, "shape": t.shape, "nbytes": t.nbytes, "shard": t.shard}
                        for n, t in self.tensors.items()
                    },
                }
            )
        )

    # ---- analysis -----------------------------------------------------------------------
    def categorize(self, rules: list[tuple[str, str]] | None = None) -> dict[str, str]:
        compiled = [(re.compile(p), c) for p, c in (rules or DEFAULT_RULES)]
        out = {}
        for name in self.tensors:
            out[name] = next((c for p, c in compiled if p.search(name)), "other")
        return out

    def summary(self, rules: list[tuple[str, str]] | None = None) -> dict:
        cats = self.categorize(rules)
        by_cat: dict[str, int] = defaultdict(int)
        by_dtype: dict[str, int] = defaultdict(int)
        expert_bytes_by_layer: dict[int, int] = defaultdict(int)
        experts_by_layer: dict[int, set[int]] = defaultdict(set)
        for name, t in self.tensors.items():
            by_cat[cats[name]] += t.nbytes
            by_dtype[t.dtype] += t.nbytes
            if cats[name] == "routed_experts":
                lm, em = _LAYER_RE.search(name), _EXPERT_RE.search(name)
                if lm:
                    layer = int(lm.group(1))
                    expert_bytes_by_layer[layer] += t.nbytes
                    if em:
                        experts_by_layer[layer].add(int(em.group(1)))
        n_layers = len(expert_bytes_by_layer)
        per_expert = {
            layer: expert_bytes_by_layer[layer] / max(1, len(experts_by_layer[layer]))
            for layer in expert_bytes_by_layer
            if experts_by_layer[layer]
        }
        total = sum(by_cat.values())
        return {
            "repo": self.repo,
            "revision": self.revision,
            "n_tensors": len(self.tensors),
            "total_bytes": total,
            "bytes_by_category": dict(sorted(by_cat.items(), key=lambda kv: -kv[1])),
            "bytes_by_dtype": dict(sorted(by_dtype.items(), key=lambda kv: -kv[1])),
            "moe_layers": n_layers,
            "experts_per_layer": sorted({len(v) for v in experts_by_layer.values()}),
            "bytes_per_routed_expert": (sorted(set(round(v) for v in per_expert.values())) if per_expert else []),
        }


def format_summary(s: dict) -> str:
    gib = 2**30
    lines = [
        f"{s['repo']} @ {s['revision'][:12]}  tensors={s['n_tensors']}",
        f"total: {s['total_bytes'] / gib:.2f} GiB ({s['total_bytes'] / 1e9:.1f} GB)",
        "by category:",
    ]
    for k, v in s["bytes_by_category"].items():
        lines.append(f"  {k:22s} {v / gib:10.3f} GiB  {100 * v / s['total_bytes']:5.1f}%")
    lines.append("by dtype:")
    for k, v in s["bytes_by_dtype"].items():
        lines.append(f"  {k:22s} {v / gib:10.3f} GiB")
    lines.append(f"MoE layers={s['moe_layers']} experts/layer={s['experts_per_layer']} "
                 f"bytes/expert={s['bytes_per_routed_expert']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("repo")
    ap.add_argument("--revision", required=True, help="pin an exact commit sha for reproducibility")
    ap.add_argument("--out", help="write full tensor inventory JSON here")
    ap.add_argument("--load", help="analyze a previously saved inventory instead of fetching")
    ap.add_argument("--json", action="store_true", help="print summary as JSON")
    a = ap.parse_args(argv)
    inv = Inventory.load(a.load) if a.load else Inventory.fetch(a.repo, a.revision)
    if a.out:
        inv.save(a.out)
    s = inv.summary()
    print(json.dumps(s, indent=2) if a.json else format_summary(s))
    return 0


if __name__ == "__main__":
    sys.exit(main())
