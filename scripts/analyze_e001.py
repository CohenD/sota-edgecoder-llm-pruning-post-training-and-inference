#!/usr/bin/env python
"""Summarize an E001 run directory into markdown tables (stdout or --out).

  python scripts/analyze_e001.py runs/E001/<stamp> --out private/results/E001_tables.md
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

CODE = ("agentic_swe", "code_python")


def load(run: Path):
    recs = [json.loads(line) for line in (run / "results.jsonl").read_text().splitlines() if line.strip()]
    manifest = json.loads((run / "manifest.json").read_text())
    return recs, manifest


def fmt(x, nd=3):
    return "—" if x is None else f"{x:.{nd}f}"


def stage_a(recs):
    out = ["## Stage A: native routing statistics (calibration split)", "",
           "| domain | ρ (fit) | consecutive overlap | U(2)/indep | U(6)/indep | U(32)/indep | U(6) | experts for 90% / 99% mass |",
           "|---|---|---|---|---|---|---|---|"]
    for r in recs:
        if r.get("stage") == "A" and "domain" in r:
            u, ind = r["union_curve_mean"], r["independent_union_mean"]
            out.append(f"| {r['domain']} | {r['rho_mean']:.2f} | {r['overlap_prev_mean']:.3f} | "
                       f"{u['2'] / ind['2']:.3f} | {u['6'] / ind['6']:.3f} | {u['32'] / ind['32']:.3f} | {u['6']:.1f} | "
                       f"{r['experts_for_90pct_mean']:.1f} / {r['experts_for_99pct_mean']:.1f} |")
    for r in recs:
        if r.get("stage") == "A" and "domain_overlap" in r:
            out += ["", "Cross-domain expert-usage similarity (router mass; JS divergence ↓, Jaccard of top-50% experts ↑):", "",
                    "| pair | JS | Jaccard top-50% |", "|---|---|---|"]
            for pair, v in sorted(r["domain_overlap"].items(), key=lambda kv: kv[1]["js"]):
                out.append(f"| {pair.replace('|', ' ↔ ')} | {v['js']:.3f} | {v['jaccard_top50pct']:.3f} |")
        if r.get("stage") == "A" and "domain" in r and r["domain"] == "agentic_swe":
            rho_l = [p["rho"] for p in r["per_layer"]]
            out += ["", f"Per-layer ρ (agentic_swe), layers 1..{len(rho_l)}: " + ", ".join(f"{x:.2f}" for x in rho_l)]
    return out


def table_bc(recs, stage):
    by = defaultdict(dict)
    for r in recs:
        if r.get("stage") == stage and "variant" in r:
            by[r["variant"]][r["domain"]] = r
    return by


def stage_b(recs):
    by = table_bc(recs, "B")
    if not by:
        return ["## Stage B: not available"]
    doms = sorted({d for v in by.values() for d in v})
    out = ["## Stage B: active-expert policies vs native (evaluation split)", "",
           "Per-domain top-1 agreement with native / ΔNLL (nats/token, ± SE):", "",
           "| variant | mean active | mass kept | " + " | ".join(doms) + " | code+agentic top-1 | all-domain top-1 |",
           "|---|---|---|" + "---|" * len(doms) + "---|---|"]
    rows = []
    for name, d in by.items():
        act = np.mean([d[x]["mean_active_experts"] for x in d])
        mk = np.mean([d[x]["mass_kept"] for x in d if d[x].get("mass_kept") is not None])
        cells = [f"{d[x]['top1_agree']:.3f} / {d[x]['delta_nll']:+.3f}±{d[x]['delta_nll_se']:.3f}" for x in doms]
        code = np.mean([d[x]["top1_agree"] for x in CODE if x in d])
        allm = np.mean([d[x]["top1_agree"] for x in d])
        rows.append((act, name, mk, cells, code, allm))
    for act, name, mk, cells, code, allm in sorted(rows, key=lambda t: -t[0]):
        out.append(f"| {name} | {act:.2f} | {mk:.3f} | " + " | ".join(cells) + f" | {code:.3f} | {allm:.3f} |")
    # matched-cost comparison against the fixed-k (renormalized) frontier
    fixed = {"native": 4, "k3": 3, "k2": 2, "k1": 1}
    pts = sorted((np.mean([by[v][x]["mean_active_experts"] for x in by[v]]), v) for v in fixed if v in by)
    if len(pts) >= 2:
        out += ["", "Matched-cost comparison (adaptive policy minus fixed-k frontier, linearly interpolated at the "
                "same mean active experts; positive = better than fixed-k):", "",
                "| variant | mean active | Δtop-1 (code+agentic) | Δtop-1 (all) | ΔΔNLL (all; negative = better) |",
                "|---|---|---|---|---|"]
        xs = [p[0] for p in pts]

        def interp(metric, doms_sel):
            ys = [np.mean([by[v][x][metric] for x in doms_sel if x in by[v]]) for _, v in pts]
            return lambda a: float(np.interp(a, xs, ys))

        for name in by:
            if name in fixed:
                continue
            d = by[name]
            act = np.mean([d[x]["mean_active_experts"] for x in d])
            code_doms = [x for x in CODE if x in d]
            t1c = np.mean([d[x]["top1_agree"] for x in code_doms]) - interp("top1_agree", code_doms)(act)
            t1a = np.mean([d[x]["top1_agree"] for x in d]) - interp("top1_agree", list(d))(act)
            dn = np.mean([d[x]["delta_nll"] for x in d]) - interp("delta_nll", list(d))(act)
            out.append(f"| {name} | {act:.2f} | {t1c:+.3f} | {t1a:+.3f} | {dn:+.3f} |")
    out += ["", "Expert union U(n) over n consecutive tokens (mean over domains), by variant:", "",
            "| variant | U(1) | U(2) | U(4) | U(6) | U(8) | U(16) | U(32) |", "|---|---|---|---|---|---|---|---|"]
    for name, d in by.items():
        u = {n: np.mean([d[x]["union_curve"][n] for x in d]) for n in ["1", "2", "4", "6", "8", "16", "32"]}
        out.append(f"| {name} | " + " | ".join(f"{u[n]:.1f}" for n in u) + " |")
    return out


def stage_c(recs):
    by = table_bc(recs, "C")
    if not by:
        return ["## Stage C: not available"]
    doms = sorted({d for v in by.values() for d in v})
    out = ["## Stage C: domain-calibrated expert keep-sets (native top-k within kept experts)", "",
           "top-1 agreement with the unpruned model / ΔNLL ± SE:", "",
           "| keep-set | " + " | ".join(doms) + " | code+agentic mean ΔNLL | other-domain mean ΔNLL |",
           "|---|" + "---|" * len(doms) + "---|---|"]
    for name, d in sorted(by.items()):
        cells = [f"{d[x]['top1_agree']:.3f} / {d[x]['delta_nll']:+.3f}±{d[x]['delta_nll_se']:.3f}" for x in doms]
        c = np.mean([d[x]["delta_nll"] for x in CODE if x in d])
        o = np.mean([d[x]["delta_nll"] for x in d if x not in CODE])
        out.append(f"| {name} | " + " | ".join(cells) + f" | {c:+.3f} | {o:+.3f} |")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--out")
    a = ap.parse_args()
    recs, man = load(Path(a.run))
    env = man.get("environment", {})
    head = [f"# E001 tables — run `{a.run}`", "",
            f"git {man.get('git', {}).get('commit', '?')[:10]} (dirty={man.get('git', {}).get('dirty')}), "
            f"torch {env.get('packages', {}).get('torch')}, transformers {env.get('packages', {}).get('transformers')}, "
            f"{env.get('cpu_count')} CPUs; wall {man.get('wall_time_s', '?')} s", ""]
    text = "\n".join(head + stage_a(recs) + [""] + stage_b(recs) + [""] + stage_c(recs)) + "\n"
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(text)
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
