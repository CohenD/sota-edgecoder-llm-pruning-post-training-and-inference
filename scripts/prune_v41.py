#!/usr/bin/env python3
"""Build an expert-pruned DeepSeek-V4.1-Flash-1214 checkpoint, streamed one shard at a time.

Subcommands (see docs/methods/v41_expert_pruning_build.md):
  fingerprint  print the expert-subset fingerprint (sha256 of the canonical per-layer kept-id list)
  derive       keep file from per-layer rankings at a retention level (uniform or per layer)
  plan         header-only: exact output sizes by component, config changes, no weight bytes read
  build        write or resume the pruned checkpoint into --out (done-markers make reruns skip shards)

Source: the pinned Hub revision by default (HTTP range reads only), or --source-dir with a local
copy. Nothing in this script contains expert-subset data; the keep file is an input.
"""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from edgecoder.flagship import prune_checkpoint as P  # noqa: E402

REPO = "deepseek-ai/DeepSeek-V4.1-Flash-1214"
REVISION = "1589ebaad349c28fa53ee02584ff0b48c1728522"
GiB = 2**30


def _source(a) -> P.Source:
    if a.source_dir:
        return P.LocalSource(a.source_dir)
    return P.HubSource(a.repo, a.revision, workers=a.workers)


def _options(a) -> P.BuildOptions:
    return P.BuildOptions(nonuniform=a.nonuniform, drop_vision=a.drop_vision, drop_dspark=a.drop_dspark,
                          tp_multiple=a.tp_multiple, keep_full_router=a.keep_full_router)


def _provenance(a) -> dict:
    try:
        from edgecoder.tracking import git_state
        git = git_state(ROOT)
    except Exception as ex:  # pragma: no cover
        git = {"error": repr(ex)}
    return {"source": {"repo": a.repo, "revision": a.revision} if not a.source_dir else {"dir": a.source_dir},
            "git": git, "command": shlex.join([sys.executable, *sys.argv])}


def cmd_fingerprint(a) -> int:
    ks = P.load_keep_file(a.keep, a.keep_name)
    print(json.dumps({"keepset_sha256": ks.fingerprint(), "counts": ks.counts()}))
    return 0


def cmd_derive(a) -> int:
    rank = {int(k): v for k, v in json.loads(Path(a.ranking).read_text()).items()}
    ret: float | dict = a.retention
    if a.retention_per_layer:
        ret = {int(k): float(v) for k, v in json.loads(Path(a.retention_per_layer).read_text()).items()}
    ks = P.keep_from_ranking(rank, ret, multiple=a.tp_multiple, n_experts=a.n_experts)
    Path(a.out).write_text(json.dumps({"layers": {k.split(".")[1]: list(v) for k, v in ks.keep.items()}}))
    print(json.dumps({"keepset_sha256": ks.fingerprint(), "kept_total": sum(ks.counts().values())}))
    return 0


def cmd_plan(a) -> int:
    src = _source(a)
    ks = P.load_keep_file(a.keep, a.keep_name)
    bp = P.plan(src, ks, _options(a))
    rep = P.size_report(bp)
    rep.update(keepset_sha256=ks.fingerprint(), config_changes=bp.config_changes, dropped=bp.dropped,
               n_output_tensors=sum(len(s.tensors) for s in bp.shards), n_shards=len(bp.shards),
               source_tensor_bytes=bp.source_total_bytes)
    rep.pop("kept_per_layer")
    if a.json_out:
        Path(a.json_out).write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: v for k, v in rep.items() if k != "by_component"}, indent=1))
    for k, v in rep["by_component"].items():
        print(f"  {k:24s} {v:>18,d} B  {v / GiB:9.3f} GiB")
    return 0


def cmd_build(a) -> int:
    src = _source(a)
    ks = P.load_keep_file(a.keep, a.keep_name)
    bp = P.plan(src, ks, _options(a))
    res = P.build(bp, src, a.out, shards=a.shards or None, verify_existing=a.verify_existing,
                  provenance=_provenance(a), min_free_bytes=int(a.min_free_gb * GiB))
    print(json.dumps(res))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, keep=True):
        p.add_argument("--repo", default=REPO)
        p.add_argument("--revision", default=REVISION)
        p.add_argument("--source-dir", default=None, help="local checkpoint directory instead of Hub range reads")
        p.add_argument("--workers", type=int, default=16)
        if keep:
            p.add_argument("--keep", required=True, help="kept-id file (.json lists or .pt bool mask[s])")
            p.add_argument("--keep-name", default=None, help="which mask inside a multi-set .pt file")
        p.add_argument("--nonuniform", choices=["count", "pad"], default="count")
        p.add_argument("--drop-vision", action="store_true", help="drop vision tower/aligner and gate.bias_vl")
        p.add_argument("--drop-dspark", action="store_true", help="drop the DSpark draft stages (mtp.*)")
        p.add_argument("--tp-multiple", type=int, default=1, help="kept count per layer must divide by this")
        p.add_argument("--keep-full-router", action="store_true",
                       help="also write router_full.safetensors (unpruned gate rows/biases + kept_ids; "
                            "metadata, not in the index)")

    p = sub.add_parser("fingerprint")
    p.add_argument("--keep", required=True)
    p.add_argument("--keep-name", default=None)
    p.set_defaults(fn=cmd_fingerprint)
    p = sub.add_parser("derive")
    p.add_argument("--ranking", required=True, help='JSON {"<layer>": [expert ids, most important first]}')
    p.add_argument("--retention", type=float, default=0.75)
    p.add_argument("--retention-per-layer", default=None, help='JSON {"<layer>": fraction}')
    p.add_argument("--n-experts", type=int, default=384)
    p.add_argument("--tp-multiple", type=int, default=1)
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_derive)
    p = sub.add_parser("plan")
    common(p)
    p.add_argument("--json-out", default=None)
    p.set_defaults(fn=cmd_plan)
    p = sub.add_parser("build")
    common(p)
    p.add_argument("--out", required=True)
    p.add_argument("--shards", nargs="*", default=None, help="subset of output shard names (default: all)")
    p.add_argument("--verify-existing", action="store_true", help="re-hash finished shards before skipping")
    p.add_argument("--min-free-gb", type=float, default=1.0)
    p.set_defaults(fn=cmd_build)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
