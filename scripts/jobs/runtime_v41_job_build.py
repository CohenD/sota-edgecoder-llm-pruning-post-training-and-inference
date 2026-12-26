"""Assemble the self-contained RUNTIME_v41 Colab job (v2 driver): PAYLOAD (runtime + builder sources, expert subsets,
HumanEval+ chat prompts, cfg) + runtime_v41_job.py.

The expert set is a parameter:
  --keep random            seeded nested random sets r17 within r25 (mechanics only)
  --keep json:PATH         {"name": {"layer": [expert ids]}} for every one of the 40 layers
Example:
  python scripts/jobs/runtime_v41_job_build.py OUT.py prompts20.json --n 16 --keep random --batch 8
"""

import argparse
import base64
import hashlib
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from edgecoder.flagship import prune_checkpoint as P  # noqa: E402


def keep_lists(spec: str, configs: list[str] | None):
    if spec == "random":
        kl = {"r17": {}, "r25": {}}
        for L in range(40):
            perm = torch.randperm(384, generator=torch.Generator().manual_seed(4100 + L)).tolist()
            kl["r25"][str(L)] = sorted(perm[:96])
            kl["r17"][str(L)] = sorted(perm[:64])
    elif spec.startswith("json:"):
        kl = json.loads(Path(spec[5:]).read_text())
    else:
        raise SystemExit(f"unknown --keep {spec}")
    for name, per in kl.items():
        assert sorted(per, key=int) == [str(L) for L in range(40)], f"{name}: need all 40 layers"
        for L, ids in per.items():
            assert ids == sorted(set(ids)) and all(0 <= i < 384 for i in ids), f"{name} L{L}: ids must be sorted unique"
    return kl


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("prompts_json")
    ap.add_argument("--n", type=int, default=16, help="number of prompts")
    ap.add_argument("--keep", default="random")
    ap.add_argument("--configs", default=None, help="comma list, first is loaded, the rest swapped in (nested)")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max-new", type=int, default=300)
    ap.add_argument("--deadline-s", type=int, default=810)
    ap.add_argument("--max-load-s", type=int, default=600)
    ap.add_argument("--extra", default="{}", help="JSON merged into cfg")
    a = ap.parse_args(argv)
    configs = a.configs.split(",") if a.configs else None
    kl = keep_lists(a.keep, configs)
    configs = configs or list(kl)
    kl = {k: kl[k] for k in configs}
    for c0, c1 in zip(configs, configs[1:], strict=False):  # noqa: RUF007  # swap reuses the previous set on the device
        assert all(set(kl[c0][L]) <= set(kl[c1][L]) for L in kl[c0]), f"{c0} must be nested in {c1}"
    fps = {k: P.KeepSpec.from_lists(v).fingerprint() for k, v in kl.items()}
    srcs = {fn: base64.b64encode((ROOT / "src/edgecoder/flagship" / fn).read_bytes()).decode()
            for fn in ("prune_checkpoint.py", "runtime_v41.py")}
    prompts = json.loads(Path(a.prompts_json).read_text())["prompts"][: a.n]
    exp_bytes = sum(len(v) for v in kl[configs[0]].values()) * 18800640
    cfg = {"deadline_s": a.deadline_s, "load_deadline_s": a.deadline_s - 240, "max_seq_len": 1024,
           "max_new": a.max_new, "n_prompts": len(prompts), "configs": configs, "min_swap_s": 300,
           "batch": a.batch, "expert_group": 8, "fuse_deq": True, "fuse_hc": True, "warm_engram": True,
           "engram_scales_local": "auto", "engram_workers": None, "tf_rows": 2, "tf_reserve_s": 90,
           "expected_load_bytes": exp_bytes + int(9.05 * 2**30), "max_load_s": a.max_load_s,
           **json.loads(a.extra)}
    payload = {"sources": srcs, "keep": kl, "fingerprints": fps, "prompts": prompts, "cfg": cfg}
    body = (Path(__file__).parent / "runtime_v41_job.py").read_text()
    enc = base64.b64encode(json.dumps(payload).encode()).decode()
    text = "import base64 as _b64, json as _json\n" f"PAYLOAD = _json.loads(_b64.b64decode('{enc}'))\n" + body
    Path(a.out).write_text(text)
    meta = {"out": a.out, "sha256": hashlib.sha256(text.encode()).hexdigest(), "bytes": len(text), "keep": a.keep,
            "fingerprints": fps, "sources_sha256": {k: hashlib.sha256(base64.b64decode(v)).hexdigest() for k, v in srcs.items()},
            "task_ids": [p["task_id"] for p in prompts], "cfg": cfg}
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
