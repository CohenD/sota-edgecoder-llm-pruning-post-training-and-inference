"""E001 runner: routing-policy elasticity, routing locality and domain-calibrated pruning (CPU).

Stages (all layer-streamed, so a checkpoint larger than RAM is fine):
  A  native routing on the calibration split  -> per-domain expert statistics
  B  routing-policy variants on the eval split -> fidelity vs native + expert usage + union curves
  C  pruned variants (masks from stage A)      -> fidelity per domain (specialization / transfer)

Outputs go to runs/E001/<utc-stamp>/ (gitignored): manifest.json, results.jsonl, stats.pt.
Usage: python scripts/run_e001.py configs/experiments/e001_topk_elasticity_gigachat_cpu.yaml [--smoke]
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
from edgecoder.eval.fidelity import Reference, compare, summarize
from edgecoder.routing import stats as rs
from edgecoder.routing.patch import RoutingController
from edgecoder.routing.policies import NativeTopK, PolicyConfig
from edgecoder.runtime.streamed import StreamedCausalLM, load_config
from edgecoder.tracking import Run


def streamed_pass(sm, ctl, ids, variants: dict, chunk_size: int):
    """variants: name -> (policy, masks|None). Records routing per variant into ctl.all_records[name]."""

    def before(v, li):
        policy, masks = variants[v]
        ctl.set_policy(policy)
        ctl.set_expert_masks(masks)
        ctl.set_tag(v)

    ctl.recording = True
    out = sm.run(ids, variants=list(variants), before_layer=before, chunk_size=chunk_size)
    ctl.recording = False
    return out


def domain_slices(counts: dict[str, int]) -> dict[str, slice]:
    out, start = {}, 0
    for d, n in counts.items():
        out[d] = slice(start, start + n)
        start += n
    return out


def criterion_name(crit: str) -> str:
    return crit if ":" not in crit else crit.rsplit(":", 1)[1]


def load_criterion(crit: str):
    """Keep-set criterion from a file: ``file:<path.py>:<function>``.

    The function receives (records, seq_len, n_experts, keep, protect, params), where records maps
    layer -> {"indices", "weights", "active"} over the calibration tokens of one source and protect
    is a [layers, n_experts] bool array or None, and returns {layer: bool mask [n_experts]} with
    exactly ``keep`` True entries per layer.
    """
    import importlib.util

    kind, path, fn = crit.split(":", 2)
    if kind != "file":
        raise ValueError(f"unknown criterion {crit!r}")
    spec = importlib.util.spec_from_file_location("criterion_plugin", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return getattr(mod, fn)


def layer_records(ctl, tag):
    return {li: r.cat() for li, r in sorted(ctl.all_records[tag].items())}


def usage_summary(recs: dict, rows: slice, seq_len: int, n_experts: int, ns) -> dict:
    """Expert usage of a variant on a token range (rows are token indices)."""
    k_mean, mass, unions = [], [], {n: [] for n in ns}
    for r in recs.values():
        idx, act = r["indices"][rows], r["active"][rows]
        k_mean.append(float(act.sum(-1).float().mean()))
        if r["mass_kept"] is not None:
            mass.append(float(r["mass_kept"][rows].float().mean()))
        for n, u in rs.union_curve(idx, act, seq_len, tuple(ns)).items():
            unions[n].append(u)
    return {"mean_active_experts": float(np.mean(k_mean)), "mass_kept": float(np.mean(mass)) if mass else None,
            "union_curve": {n: float(np.mean(v)) for n, v in unions.items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--smoke", action="store_true", help="tiny sizes to validate the pipeline end to end")
    ap.add_argument("--stages", default="ABC",
                    help="stages to run; B always runs (it computes the native reference), e.g. --stages B")
    ap.add_argument("--calib-stats", help="calib_stats.pt from an earlier run (stage C without stage A)")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    if a.smoke:
        cfg["domains"] = {d: {"calib": 2, "eval": 2} for d in list(cfg["domains"])[:3]}
        cfg["seq_len"] = 128
        cfg["policies"] = {k: v for k, v in cfg["policies"].items() if k in ("native", "k2", "topp_0.8")}
        cfg["pruning"]["keep_fractions"] = [0.5]
        cfg["pruning"]["calib_sources"] = {"agentic": ["agentic_swe"]}
    torch.manual_seed(cfg["seed"])
    torch.set_num_threads(max(1, torch.get_num_threads()))
    run = Run(cfg.get("experiment_id", "E001") + ("-smoke" if a.smoke else ""), {**cfg, "stages": a.stages})
    L = cfg["seq_len"]

    mcfg = load_config(cfg["model"]["local_dir"])
    tok = AutoTokenizer.from_pretrained(cfg["model"]["local_dir"], config=mcfg)
    sm = StreamedCausalLM(cfg["model"]["local_dir"], dtype=getattr(torch, cfg["model"]["dtype"]))
    ctl = RoutingController(sm.model, NativeTopK())
    E = ctl.n_experts

    # ---- data ------------------------------------------------------------------------------
    t0 = time.time()
    calib, evals = [], []
    for d, n in cfg["domains"].items():
        seqs = build_sequences(SOURCES[d], tok, L, n["calib"], n["eval"])
        calib.append(seqs["calib"])
        evals.append(seqs["eval"])
    calib_ids, eval_ids = torch.cat(calib), torch.cat(evals)
    cs = domain_slices({d: n["calib"] for d, n in cfg["domains"].items()})
    es = domain_slices({d: n["eval"] for d, n in cfg["domains"].items()})
    run.log({"stage": "data", "calib_shape": list(calib_ids.shape), "eval_shape": list(eval_ids.shape),
             "sources": {d: {"dataset": SOURCES[d].dataset, "revision": SOURCES[d].revision,
                             "license": SOURCES[d].license} for d in cfg["domains"]},
             "secs": round(time.time() - t0, 1)})

    def tok_rows(sl: slice) -> slice:
        return slice(sl.start * L, sl.stop * L)

    # ---- stage A: calibration statistics -----------------------------------------------------
    if "A" not in a.stages:
        stats = torch.load(a.calib_stats, weights_only=False) if a.calib_stats else {"freq": {}, "mass": {}}
        freq, mass, first = stats["freq"], stats["mass"], stats.get("first", {})
    t0 = time.time()
    if "A" in a.stages:
        streamed_pass(sm, ctl, calib_ids, {"calib_native": (NativeTopK(), None)}, cfg["chunk_size"])
        recA = layer_records(ctl, "calib_native")
        freq = {d: np.stack([rs.frequency(r["indices"][tok_rows(sl)], r["active"][tok_rows(sl)], E) for r in recA.values()])
                for d, sl in cs.items()}
        mass = {d: np.stack([rs.weight_mass(r["indices"][tok_rows(sl)], r["weights"][tok_rows(sl)].float(),
                                            r["active"][tok_rows(sl)], E) for r in recA.values()]) for d, sl in cs.items()}
        doms = list(cs)
        overlap = {f"{x}|{y}": {"js": float(np.mean([rs.js_divergence(freq[x][li] + 1e-9, freq[y][li] + 1e-9)
                                                      for li in range(len(recA))])),
                                "jaccard_top50pct": float(np.mean([rs.topm_jaccard(mass[x][li], mass[y][li], E // 2)
                                                                   for li in range(len(recA))]))}
                   for i, x in enumerate(doms) for y in doms[i + 1:]}
        for d, sl in cs.items():
            n_tok = (sl.stop - sl.start) * L
            per_layer = []
            for li, r in recA.items():
                rows = tok_rows(sl)
                curve = rs.union_curve(r["indices"][rows], r["active"][rows], L, tuple(cfg["union_ns"]))
                fit = rs.fit_locality(curve, freq[d][li], n_tok)
                per_layer.append({"curve": curve, "rho": fit["rho"],
                                  "overlap_prev": rs.consecutive_overlap(r["indices"][rows], r["active"][rows], L),
                                  "experts_for_90pct": rs.experts_for_share(freq[d][li], 0.9),
                                  "experts_for_99pct": rs.experts_for_share(freq[d][li], 0.99)})
            run.log({"stage": "A", "domain": d,
                     "rho_mean": float(np.mean([p["rho"] for p in per_layer])),
                     "overlap_prev_mean": float(np.mean([p["overlap_prev"] for p in per_layer])),
                     "union_curve_mean": {n: float(np.mean([p["curve"][n] for p in per_layer])) for n in cfg["union_ns"]},
                     "independent_union_mean": {n: float(np.mean([rs.independent_union(freq[d][li], n_tok, n)
                                                                  for li in range(len(recA))])) for n in cfg["union_ns"]},
                     "experts_for_90pct_mean": float(np.mean([p["experts_for_90pct"] for p in per_layer])),
                     "experts_for_99pct_mean": float(np.mean([p["experts_for_99pct"] for p in per_layer])),
                     "per_layer": per_layer})
        run.log({"stage": "A", "domain_overlap": overlap, "secs": round(time.time() - t0, 1)})
        first = {d: np.stack([rs.first_token_counts(r["indices"][tok_rows(sl)], r["active"][tok_rows(sl)], L, E)
                              for r in recA.values()]) for d, sl in cs.items()}
        torch.save({"freq": freq, "mass": mass, "first": first}, run.dir / "calib_stats.pt")
        ctl.reset_records()

    # ---- stage B: routing policies -------------------------------------------------------------
    t0 = time.time()
    variants = {name: (PolicyConfig(**spec).build(), None) for name, spec in cfg["policies"].items()}
    hs = streamed_pass(sm, ctl, eval_ids, variants, cfg["chunk_size"])
    labels = eval_ids[:, 1:]
    refs: dict[str, Reference] = {}
    for d, sl in es.items():  # reference = native routing
        parts = []
        for i in range(sl.start, sl.stop):
            lg = sm.logits(hs["native"][i:i + 1, :-1])[0]
            parts.append(Reference.from_logits(lg, labels[i], cfg["ref_topk"]))
        refs[d] = Reference.cat(parts)

    def evaluate(stage, name, h, recs):
        for d, sl in es.items():
            per = {"kl": [], "top1_agree": [], "nll": []}
            for i in range(sl.start, sl.stop):
                lg = sm.logits(h[i:i + 1, :-1])[0]
                j = i - sl.start
                ref_i = Reference(*(getattr(refs[d], f)[j * (L - 1):(j + 1) * (L - 1)]
                                    for f in ("ids", "logp", "tail", "argmax", "nll")))
                for k, v in compare(ref_i, lg, labels[i]).items():
                    per[k].append(v)
            per = {k: torch.cat(v) for k, v in per.items()}
            rec = {"stage": stage, "variant": name, "domain": d, **summarize(per, refs[d].nll),
                   "ref_topk_mass": float((1 - refs[d].tail.exp()).mean())}
            if recs is not None:
                rec.update(usage_summary(recs, tok_rows(sl), L, E, cfg["union_ns"]))
            run.log(rec)

    for name in variants:
        evaluate("B", name, hs[name], layer_records(ctl, name))
    run.log({"stage": "B", "secs": round(time.time() - t0, 1)})
    del hs
    ctl.reset_records()

    # ---- stage C: domain-calibrated pruning ----------------------------------------------------
    if "C" in a.stages:
        t0 = time.time()
        pc = cfg["pruning"]
        criteria = pc.get("criteria") or [pc["criterion"]]
        pvariants = {}
        for src_name, src_doms in pc["calib_sources"].items():
            # optionally protect experts routed at the window's first (attention-sink) position in at least
            # `protect_first_token` (fraction) of the calibration windows of this source
            thr = pc.get("protect_first_token")
            n_win = sum(cfg["domains"][d]["calib"] for d in src_doms)
            prot = (sum(first[d] for d in src_doms) / n_win >= thr) if thr else None
            tag = "_sinkprot" if prot is not None else ""
            for crit in criteria:
                ctag = "" if len(criteria) == 1 else f"_{criterion_name(crit)}"
                for frac in pc["keep_fractions"]:
                    keep = round(E * frac)
                    if crit in ("mass", "freq"):
                        score = mass if crit == "mass" else freq
                        agg = sum(score[d] for d in src_doms)
                        if prot is None:
                            masks = {li: rs.prune_mask(agg[li], keep) for li in range(agg.shape[0])}
                        else:
                            masks = {li: rs.protected_prune_mask(agg[li], keep, prot[li])
                                     for li in range(agg.shape[0])}
                    else:
                        if "A" not in a.stages:
                            raise SystemExit("plugin criteria need stage A routing records in the same run")
                        rows = [tok_rows(cs[d]) for d in src_doms]
                        src_recs = {li: {f: torch.cat([r[f][x] for x in rows]) for f in ("indices", "weights", "active")}
                                    for li, r in recA.items()}
                        masks = load_criterion(crit)(src_recs, L, E, keep, prot, pc.get("criterion_params", {}))
                    pvariants[f"prune_{src_name}_keep{frac}{tag}{ctag}"] = (NativeTopK(), masks)
        hs = streamed_pass(sm, ctl, eval_ids, pvariants, cfg["chunk_size"])
        for name in pvariants:
            evaluate("C", name, hs[name], layer_records(ctl, name))
        run.log({"stage": "C", "secs": round(time.time() - t0, 1)})
    run.finish({"status": "ok"})
    print("done:", run.dir)


if __name__ == "__main__":
    main()
