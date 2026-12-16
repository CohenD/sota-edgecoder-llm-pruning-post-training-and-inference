#!/usr/bin/env python
"""E002: teacher-forced MTP draft acceptance under active-expert reduction and expert pruning (CPU).

Protocol: experiments/E002-mtp-acceptance/README.md. Usage:
  python scripts/run_e002.py configs/experiments/e002_mtp_acceptance_gigachat_cpu.yaml [--smoke]
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from transformers import AutoTokenizer

from edgecoder.data.sources import SOURCES, build_sequences
from edgecoder.routing import stats as rs
from edgecoder.routing.patch import RoutingController
from edgecoder.routing.policies import NativeTopK, PolicyConfig
from edgecoder.runtime.mtp import MTPHead
from edgecoder.runtime.streamed import StreamedCausalLM, load_config
from edgecoder.tracking import Run


def argmax_chunks(fn, n: int, chunk: int = 2) -> torch.Tensor:
    return torch.cat([fn(slice(i, i + chunk)).argmax(-1) for i in range(0, n, chunk)])


def keep_masks(stats_path: Path, source: list[str], frac: float, n_experts: int) -> dict[int, torch.Tensor]:
    mass = torch.load(stats_path, weights_only=False)["mass"]
    agg = sum(mass[d] for d in source)
    return {li: rs.prune_mask(agg[li], round(n_experts * frac)) for li in range(agg.shape[0])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    if a.smoke:
        cfg["domains"] = {d: 1 for d in list(cfg["domains"])[:2]}
        cfg["seq_len"] = 64
        cfg["variants"] = {k: cfg["variants"][k] for k in list(cfg["variants"])[:3]}
    torch.manual_seed(cfg["seed"])
    run = Run(cfg["experiment_id"] + ("-smoke" if a.smoke else ""), cfg)
    m = cfg["model"]
    tok = AutoTokenizer.from_pretrained(m["local_dir"], config=load_config(m["local_dir"]))
    sm = StreamedCausalLM(m["local_dir"])
    ctl = RoutingController(sm.model, NativeTopK())
    mtp = MTPHead(sm)
    mtp_ctl = RoutingController(mtp.layer, NativeTopK())
    E, L = ctl.n_experts, cfg["seq_len"]

    t0 = time.time()
    seqs, spans, start = [], {}, 0
    for d, n in cfg["domains"].items():
        s = build_sequences(SOURCES[d], tok, L, 0, n)["eval"]
        seqs.append(s)
        spans[d] = slice(start, start + n)
        start += n
    ids = torch.cat(seqs)
    run.log({"stage": "data", "shape": list(ids.shape), "secs": round(time.time() - t0, 1)})

    stats_path = Path(cfg["e001_calib_stats"]) if cfg.get("e001_calib_stats") else None
    variants = {}
    for name, spec in cfg["variants"].items():
        masks = None
        if spec.get("keep") and stats_path and stats_path.exists():
            masks = keep_masks(stats_path, spec["keep"]["source"], spec["keep"]["frac"], E)
        elif spec.get("keep"):
            continue  # keep-set variants need E001 calibration statistics
        variants[name] = (PolicyConfig(spec.get("policy", "native"), spec.get("params", {})).build(), masks,
                          PolicyConfig(spec.get("draft_policy", "native"), spec.get("draft_params", {})).build())

    t0 = time.time()

    def before(v, li):
        ctl.set_policy(variants[v][0])
        ctl.set_expert_masks(variants[v][1])

    normed = sm.run(ids, variants=list(variants), before_layer=before, chunk_size=cfg["chunk_size"])
    prenorm = sm.last_prenorm
    run.log({"stage": "main_pass", "secs": round(time.time() - t0, 1)})

    t0 = time.time()
    main_arg = {v: argmax_chunks(lambda sl, v=v: sm.logits(normed[v][sl]), len(ids)) for v in variants}
    results = {}
    for v, (_, _, draft_policy) in variants.items():
        mtp_ctl.set_policy(draft_policy)
        h_main = prenorm[v] if cfg["mtp_hidden"] == "prenorm" else normed[v]
        # for the native variant also test the other hidden-state convention (pre- vs post-final-norm)
        hid = {"prenorm": prenorm[v], "normed": normed[v]} if v == "native" else {cfg["mtp_hidden"]: h_main}
        for kind, h in hid.items():
            draft = argmax_chunks(lambda sl, h=h: mtp(h[sl], ids[sl]), len(ids))  # [N, L-1]: row j predicts j+2
            for d, sp in spans.items():
                dr, tgt = draft[sp], main_arg[v][sp][:, 1:]
                nat = main_arg["native"][sp][:, 1:] if "native" in main_arg else None
                rec = {"stage": "acceptance", "variant": v, "hidden": kind, "domain": d,
                       "alpha_self": float((dr == tgt).float().mean()),
                       "alpha_vs_native_target": float((dr == nat).float().mean()) if nat is not None else None,
                       "draft_acc_text": float((dr[:, :-1] == ids[sp][:, 2:]).float().mean()),
                       "main_acc_text": float((main_arg[v][sp][:, :-1] == ids[sp][:, 1:]).float().mean()),
                       "main_top1_agree_native": float((main_arg[v][sp] == main_arg["native"][sp]).float().mean())
                       if "native" in main_arg else None,
                       "n_positions": int(dr.numel())}
                run.log(rec)
                results[(v, kind, d)] = rec
    summary = {f"{v}|{k}": {"alpha_self_mean": float(np.mean([r["alpha_self"] for (vv, kk, _), r in results.items()
                                                                if vv == v and kk == k]))}
               for (v, k, _) in results}
    run.log({"stage": "mtp", "secs": round(time.time() - t0, 1)})
    run.finish(summary)
    print(summary)


if __name__ == "__main__":
    main()
