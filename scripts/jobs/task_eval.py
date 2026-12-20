#!/usr/bin/env python
"""Task-level evaluation of routing variants (active-expert policies, expert subsets) on an HF MoE.

A self-contained job script: it runs unchanged on a fresh remote VM (via edgecoder.compute, e.g.
`colab run`) or locally. For every variant it:
  1. optionally trains a light recovery stage in place (router / expert adapters; `recovery:`),
  2. generates greedy solutions for HumanEval+ / MBPP+ (EvalPlus prompts, instruct style) and, if
     configured, LiveCodeBench (date-filtered) and GSM8K; scores MMLU from answer-letter logits,
  3. records routing for every generated token when `record_routing` is true (union curves, locality),
  4. executes solutions (EvalPlus, LCB tests) only when --execute is given, on an isolated VM, in a
     background thread so the GPU keeps generating.
Everything is written under --out and re-tarred to <out>.tar.gz after every variant, so a job that
hits its wall-clock cap still leaves the finished variants behind.

Expert subsets (`keep_sets.sets`) are per-layer masks with the same expert count in every layer, built from
calibration windows (calib split only) by frequency, router mass, contribution (router-weighted mean
expert-output norm) or at random; optional protection of position-0 (sink) experts. Variants can
also use per-request expert subsets (chosen from each prompt's own prefill routing), a non-uniform static
k per layer (`layer_k`), and a mask bypass for tokens whose routing the mask would cut most.

Smoke test (CPU, tiny random model, no weight downloads, no code execution):
  python scripts/jobs/task_eval.py --config configs/experiments/g001_task_eval_minicpm5.yaml --smoke
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import subprocess
import sys
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PINNED = [
    "transformers==5.27.1",
    "evalplus==0.3.1",
    "datasets>=5,<6",
    "pyyaml",
]
REPO = "https://github.com/CohenD/sota-edgecoder-llm-pruning-post-training-and-inference"

INSTRUCTION = "Please provide a self-contained Python script that solves the following problem in a markdown code block:"
RESPONSE_PREFIX = ("Below is a Python script with a self-contained function that solves the problem and passes "
                   "corresponding tests:")
CODE_SETS = ("humaneval", "mbpp")


def install(edgecoder_ref: str) -> None:
    pkgs = [*PINNED, f"edgecoder @ git+{REPO}@{edgecoder_ref}"]
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *pkgs])


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---- problems -----------------------------------------------------------------------------------
def load_problems(cfg: dict, limit: int | None, smoke: bool) -> dict[str, dict]:
    datasets = cfg.get("datasets", ["humaneval", "mbpp"])
    if smoke:  # tiny synthetic problems; no network, never executed
        out = {"humaneval": {f"Smoke/{i}": {"task_id": f"Smoke/{i}", "prompt": f"def f{i}(x):\n    \"\"\"Return x+{i}.\"\"\"\n",
                                            "entry_point": f"f{i}"} for i in range(3)}}
        if "mmlu" in datasets:
            out["mmlu"] = {f"mmlu/s/{i}": {"task_id": f"mmlu/s/{i}", "subject": "smoke", "question": f"{i}+1=?",
                                           "choices": [str(i), str(i + 1), "x", "y"], "answer": 1} for i in range(3)}
        if "gsm8k" in datasets:
            out["gsm8k"] = {f"gsm8k/{i}": {"task_id": f"gsm8k/{i}", "question": f"What is {i}+1?", "answer": str(i + 1)}
                            for i in range(2)}
        if "lcb" in datasets:
            out["lcb"] = {f"lcb/s{i}": {"task_id": f"lcb/s{i}", "platform": "smoke", "contest_id": "s", "contest_date":
                                        "2025-01-01", "difficulty": "easy", "content": "Print the sum of two integers.",
                                        "starter_code": "", "func_name": None,
                                        "tests": [{"input": "1 2\n", "output": "3\n", "testtype": "stdin"}]}
                          for i in range(2)}
        return out
    if any(d not in CODE_SETS for d in datasets):  # only needed beyond EvalPlus (keeps older refs working)
        from edgecoder.eval import benchmarks as bm

    out = {}
    for d in datasets:
        if d in CODE_SETS:
            from evalplus.data import get_human_eval_plus, get_mbpp_plus

            probs = {"humaneval": get_human_eval_plus, "mbpp": get_mbpp_plus}[d]()
            keys = sorted(probs)[:limit] if limit else sorted(probs)
            out[d] = {k: probs[k] for k in keys}
        elif d == "mmlu":
            m = cfg["mmlu"]
            rows = bm.load_mmlu(m["revision"], m["per_subject"])
            out[d] = {r["task_id"]: r for r in (rows[:limit] if limit else rows)}
        elif d == "gsm8k":
            g = cfg["gsm8k"]
            out[d] = {r["task_id"]: r for r in bm.load_gsm8k(g["revision"], limit or g["n"])}
        elif d == "lcb":
            c = cfg["lcb"]
            rows = bm.load_lcb(c["revision"], c["files"], c["date_from"], c.get("date_to"), limit or c.get("limit"))
            out[d] = {r["task_id"]: r for r in rows}
        else:
            raise ValueError(f"unknown dataset {d}")
        log(f"dataset {d}: {len(out[d])} problems")
    return out


def chat_text(tok, user: str, system: str | None = None) -> str:
    chat = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
    try:
        return tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except Exception:
        return tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)


def build_prompt(tok, problem: dict, dname: str = "humaneval") -> str:
    if dname in CODE_SETS:
        msg = f"{INSTRUCTION}\n```python\n{problem['prompt'].strip()}\n```"
        return chat_text(tok, msg) + RESPONSE_PREFIX + "\n```python\n"
    from edgecoder.eval import benchmarks as bm

    if dname == "lcb":
        return chat_text(tok, bm.lcb_message(problem), bm.LCB_SYSTEM) + "```python\n"
    if dname == "gsm8k":
        return chat_text(tok, bm.gsm8k_message(problem))
    if dname == "mmlu":
        return chat_text(tok, bm.mmlu_message(problem))
    raise ValueError(dname)


# ---- expert subsets ----------------------------------------------------------------------------------
def set_layer_policies(ctl, policies) -> None:
    """Per-layer policy overrides; tolerated as a no-op on older edgecoder refs when nothing is overridden."""
    if hasattr(ctl, "set_layer_policies"):
        ctl.set_layer_policies(policies)
    elif policies:
        raise RuntimeError("per-layer policies need an edgecoder ref with RoutingController.set_layer_policies")


def legacy_masks(model, tok, ctl, spec: dict, device, smoke: bool) -> dict:
    """G001 form (no `sets`): router-mass masks per calib source x keep fraction (unchanged behaviour)."""
    import numpy as np
    import torch

    from edgecoder.data.sources import SOURCES, build_sequences
    from edgecoder.routing import stats as rs
    from edgecoder.routing.policies import NativeTopK

    E = ctl.n_experts
    masks = {}
    for src_name, sources in spec["calib_sources"].items():
        ctl.set_policy(NativeTopK())
        ctl.reset_records()
        for s in sources:
            if smoke:
                ids = torch.randint(0, tok.vocab_size, (2, 32))
            else:
                ids = build_sequences(SOURCES[s], tok, spec["seq_len"], spec["n_windows"], 1)["calib"]
            with torch.inference_mode(), ctl.recording_into():
                for chunk in ids.split(4):
                    model(chunk.to(device))
        cats = [r.cat() for _, r in sorted(ctl.records.items())]
        mass = np.stack([rs.weight_mass(c["indices"], c["weights"].float(), c["active"], E) for c in cats])
        for frac in spec["keep_fractions"]:
            keep = round(E * frac)
            masks[f"{src_name}_keep{frac}"] = {li: rs.prune_mask(mass[li], keep) for li in range(mass.shape[0])}
        ctl.reset_records()
    return masks


def calib_windows(tok, sources: list[str], spec: dict, offset: int, smoke: bool):
    import torch

    from edgecoder.data.sources import SOURCES, build_sequences

    n, L = spec["n_windows"], spec["seq_len"]
    v2 = set()
    if spec.get("use_v2_sources"):  # opt-in: enabling it runs the optional sets that need v2 sources (more CU)
        from edgecoder.data.sources_v2 import SOURCES_V2
        v2 = {s for s in sources if s in SOURCES_V2}
    missing = [s for s in sources if s not in SOURCES and s not in v2]
    if missing:
        raise KeyError(missing[0])
    if spec.get("split_windows_across_sources"):  # equal calibration tokens per set, whatever the source count
        n = -(-n // len(sources))
    if smoke:
        g = torch.Generator().manual_seed(offset + sum(map(ord, "".join(sources))))
        return torch.randint(0, tok.vocab_size, (2, 32), generator=g)
    parts = []
    for s in sources:
        if s in v2:
            from edgecoder.data.sources_v2 import build_sequences_v2
            ids = build_sequences_v2(s, tok, L, offset + n, 0)["calib"]
        else:
            ids = build_sequences(SOURCES[s], tok, L, offset + n, 0)["calib"]
        parts.append(ids[offset:offset + n])
    return torch.cat(parts)


def build_keep_sets(model, tok, ctl, spec: dict, device, smoke: bool) -> tuple[dict, dict, dict]:
    """Returns (masks by set name, per-layer k lists by name, metadata incl. digests and skipped sets)."""
    import numpy as np
    import torch

    meta = {"digests": {}, "skipped": {}, "protected_per_layer": {}, "jaccard": {}}
    sets = spec.get("sets")
    if sets is None:  # legacy G001 form: router mass x calib_sources x keep_fractions (works on older refs)
        return legacy_masks(model, tok, ctl, spec, device, smoke), {}, meta

    from edgecoder.routing import expert_selection as ks
    from edgecoder.routing import stats as rs
    from edgecoder.routing.policies import NativeTopK

    E, Lyr = ctl.n_experts, ctl.n_layers
    masks, layer_k = {}, {}
    observers: dict[tuple, ks.ExpertObserver] = {}
    ctl.set_policy(NativeTopK())
    ctl.set_expert_masks(None)
    set_layer_policies(ctl, None)

    def observer(source: str, offset: int, need_contrib: bool):
        key = (source, offset)
        if key in observers and (observers[key].contribution or not need_contrib):
            return observers[key]
        ids = calib_windows(tok, spec["calib_sources"][source], spec, offset, smoke)
        seq = ids.shape[1]
        obs = ks.ExpertObserver(model, E, contribution=need_contrib, seq_len=seq)
        with torch.inference_mode(), obs:
            for chunk in ids.split(spec.get("calib_batch", 4)):
                model(chunk.to(device))
                obs.count_windows(chunk.shape[0])
        observers[key] = obs
        log(f"  calibration {source} offset {offset}: {ids.shape[0]} windows x {seq}")
        return obs

    need_c = {(s.get("source"), s.get("window_offset", 0)) for s in sets.values() if s.get("criterion") == "contribution"}
    for name, s in sets.items():
        crit, frac = s["criterion"], float(s.get("fraction", 1.0))
        keep = round(E * frac)
        try:
            if crit == "random":
                masks[name] = ks.random_masks(Lyr, E, keep, int(s.get("seed", 0)))
            else:
                src, off = s["source"], int(s.get("window_offset", 0))
                obs = observer(src, off, (src, off) in need_c)
                if crit == "layer_k":
                    layer_k[name] = ks.allocate_layer_k(obs.weight_profile(), float(s["mean_k"]),
                                                        int(s.get("k_min", 1)))
                    meta["digests"][name] = layer_k[name]
                    continue
                protect = obs.sink_experts(float(s.get("sink_share", 0.25))) if s.get("protect_sinks") else None
                if protect is not None:
                    meta["protected_per_layer"][name] = protect.sum(1).tolist()
                masks[name] = ks.keep_masks(obs.scores(crit), keep, protect)
        except KeyError as e:
            if not s.get("optional"):
                raise
            meta["skipped"][name] = f"calibration source unavailable: {e}"
            log(f"  expert subset {name} skipped (optional; source {e} unavailable)")
            continue
        meta["digests"][name] = ks.mask_digest(masks[name])
    meta["observer_state"] = {f"{k[0]}@{k[1]}": o.state() for k, o in observers.items()}
    # overlap between sets (Jaccard, mean over layers) for interpretation
    names = sorted(masks)
    meta["jaccard"] = {f"{a}|{b}": float(np.mean([rs.topm_jaccard(masks[a][li].float().numpy(),
                                                                    masks[b][li].float().numpy(),
                                                                    int(masks[a][li].sum()))
                                                   for li in range(Lyr)]))
                       for i, a in enumerate(names) for b in names[i + 1:]
                       if int(masks[a][0].sum()) == int(masks[b][0].sum())}
    return masks, layer_k, meta


def per_request_masks(model, ctl, enc, frac: float, criterion: str = "mass"):
    """[B, E] expert subset per sequence from the prompt's own (native) prefill routing."""
    import torch

    from edgecoder.routing.policies import NativeTopK

    E = ctl.n_experts
    keep = round(E * frac)
    saved = ctl.policy, ctl.expert_masks, getattr(ctl, "layer_policies", None)
    ctl.set_policy(NativeTopK())
    ctl.set_expert_masks(None)
    set_layer_policies(ctl, None)
    ctl.reset_records()
    with torch.inference_mode(), ctl.recording_into():
        model(**enc)
    B, S = enc["input_ids"].shape
    att = enc["attention_mask"].bool().cpu()
    out = {}
    for li, r in ctl.records.items():
        c = r.cat()
        idx = c["indices"].long().view(B, S, -1)
        w = (c["weights"].float() if criterion == "mass" else torch.ones_like(c["weights"].float())).view(B, S, -1)
        w = w * (c["active"].view(B, S, -1) & att[:, :, None])
        score = torch.zeros(B, E).scatter_add_(1, idx.flatten(1), w.flatten(1))
        m = torch.zeros(B, E, dtype=torch.bool)
        m.scatter_(1, score.topk(keep, dim=1).indices, True)
        out[li] = m
    ctl.reset_records()
    ctl.set_policy(saved[0])
    ctl.set_expert_masks(saved[1])
    set_layer_policies(ctl, saved[2])
    return out


# ---- generation and scoring ---------------------------------------------------------------------
def decode_streams(ctl, gen_lengths: list[int]):
    """Split recorded routing into per-sequence decode streams, per layer.

    Record 0 is the prompt prefill; record j >= 1 is the decode step that consumes generated token j,
    so a sequence that generated n tokens contributes steps 1..n-1. Returns
    {layer: [(indices [n-1, K], active [n-1, K], mass_kept [n-1] or None), ...]}.
    """
    import torch

    streams = {}
    for li, r in ctl.records.items():
        if len(r.indices) < 2:
            continue
        steps_i, steps_a = torch.stack(r.indices[1:]), torch.stack(r.active[1:])  # [steps, B, K]
        steps_m = torch.stack(r.mass_kept[1:]) if len(r.mass_kept) > 1 else None  # [steps, B]
        streams[li] = [(steps_i[: max(n - 1, 0), b], steps_a[: max(n - 1, 0), b],
                        steps_m[: max(n - 1, 0), b] if steps_m is not None else None)
                       for b, n in enumerate(gen_lengths)]
    return streams


def gen_settings(cfg: dict, dname: str, smoke: bool) -> dict:
    base = {"max_new_tokens": cfg.get("max_new_tokens", 768), "stop_strings": cfg.get("stop_strings")}
    base |= (cfg.get("generation") or {}).get(dname, {})
    if smoke:
        base["max_new_tokens"] = 8
    return base


def run_variant(model, tok, ctl, problems, spec, ctx, args, device):
    """Generate (or score) every dataset for the current routing state. Returns samples, usage."""
    import numpy as np
    import torch

    from edgecoder.routing import stats as rs

    record = spec.get("record_routing", args.record_routing)
    samples, all_streams = {}, {}
    active_sum, active_n, mass_sum, n_gen_tokens, n_capped = 0.0, 0, 0.0, 0, 0
    t0 = time.time()
    tok.padding_side = "left"
    datasets = spec.get("datasets") or list(problems)
    pr = spec.get("per_request")
    for dname in datasets:
        if dname not in problems:
            continue
        items = list(problems[dname].values())
        samples[dname] = []
        if dname == "mmlu":
            samples[dname] = score_mmlu(model, tok, ctl, items, args.batch_size, device, pr)
            continue
        gs = gen_settings(args.cfg, dname, args.smoke)
        for i in range(0, len(items), args.batch_size):
            batch = items[i:i + args.batch_size]
            enc = tok([build_prompt(tok, p, dname) for p in batch], return_tensors="pt", padding=True,
                      add_special_tokens=False).to(device)
            if pr:
                ctl.set_expert_masks(per_request_masks(model, ctl, enc, float(pr["fraction"]),
                                                       pr.get("criterion", "mass")))
            ctl.reset_records()
            kw = {}
            if gs.get("stop_strings"):
                kw = {"stop_strings": gs["stop_strings"], "tokenizer": tok}
            with torch.inference_mode():
                if record:
                    with ctl.recording_into():
                        out = model.generate(**enc, max_new_tokens=gs["max_new_tokens"], do_sample=False,
                                             pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id, **kw)
                else:
                    out = model.generate(**enc, max_new_tokens=gs["max_new_tokens"], do_sample=False,
                                         pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id, **kw)
            gen = out[:, enc["input_ids"].shape[1]:]
            eos = set(tok.eos_token_id if isinstance(tok.eos_token_id, list) else [tok.eos_token_id])
            if getattr(model.generation_config, "eos_token_id", None) is not None:
                g_eos = model.generation_config.eos_token_id
                eos |= set(g_eos if isinstance(g_eos, list) else [g_eos])
            lengths = []
            for b, p in enumerate(batch):
                g = gen[b].tolist()
                n = next((j + 1 for j, t in enumerate(g) if t in eos or t == tok.pad_token_id), len(g))
                n_capped += int(n >= gs["max_new_tokens"])
                lengths.append(n)
                text = tok.decode(g[:n], skip_special_tokens=True)
                row = {"task_id": p["task_id"], "raw": text, "n_tokens": n}
                if dname in CODE_SETS:
                    row["solution"] = extract_code(text, p.get("entry_point"))
                elif dname == "lcb":
                    row["solution"] = text.split("```")[0]
                elif dname == "gsm8k":
                    from edgecoder.eval.benchmarks import gsm8k_correct

                    row["correct"] = gsm8k_correct(text, p["answer"])
                samples[dname].append(row)
            n_gen_tokens += sum(lengths)
            if record:
                for li, s in decode_streams(ctl, lengths).items():
                    all_streams.setdefault(li, []).extend((i_, a_) for i_, a_, _ in s)
                    for _, act, mk in s:
                        active_sum += float(act.sum())
                        active_n += act.shape[0]
                        if mk is not None:
                            mass_sum += float(mk.float().sum())
            log(f"  {dname} {i + len(batch)}/{len(items)}")
    wall = time.time() - t0
    E = ctl.n_experts
    union, rho = {}, []
    for li, streams in sorted(all_streams.items()):
        union[li] = rs.union_curve_ragged(streams, ns=tuple(args.union_ns))
        cat_i = torch.cat([s[0] for s in streams]) if streams else None
        if cat_i is not None and cat_i.numel():
            cat_a = torch.cat([s[1] for s in streams])
            counts = rs.frequency(cat_i, cat_a, E)
            rho.append(rs.fit_locality(union[li], counts, cat_i.shape[0])["rho"])
    usage = {
        "mean_active_experts": active_sum / max(active_n, 1) if record else None,
        "mean_mass_kept": mass_sum / max(active_n, 1) if record else None,
        "union_curve_mean": {n: float(np.mean([u[n] for u in union.values() if n in u]))
                             for n in args.union_ns if any(n in u for u in union.values())},
        "rho_mean": float(np.mean(rho)) if rho else None,
        "rho_per_layer": rho,
        "generated_tokens": n_gen_tokens,
        "capped_generations": n_capped,
        "wall_s": wall,
        "gen_tok_per_s": n_gen_tokens / wall if wall else None,
        "layers_recorded": max(len(all_streams), 1),
    }
    return samples, usage


def score_mmlu(model, tok, ctl, items, batch_size, device, pr=None):
    import torch

    from edgecoder.eval.benchmarks import LETTERS

    cand = []
    for L in LETTERS:
        ids = {tok.encode(L, add_special_tokens=False)[0], tok.encode(" " + L, add_special_tokens=False)[-1]}
        cand.append(sorted(ids))
    rows = []
    for i in range(0, len(items), batch_size):
        batch = items[i:i + batch_size]
        enc = tok([build_prompt(tok, p, "mmlu") for p in batch], return_tensors="pt", padding=True,
                  add_special_tokens=False).to(device)
        if pr:
            ctl.set_expert_masks(per_request_masks(model, ctl, enc, float(pr["fraction"]), pr.get("criterion", "mass")))
        with torch.inference_mode():
            logits = model(**enc).logits[:, -1].float()
        lp = torch.log_softmax(logits, -1)
        for b, p in enumerate(batch):
            sc = [float(torch.logsumexp(lp[b, c], 0)) for c in cand]
            pred = int(max(range(4), key=lambda j: sc[j]))
            rows.append({"task_id": p["task_id"], "subject": p["subject"], "pred": pred, "answer": p["answer"],
                         "correct": pred == p["answer"], "letter_mass": float(sum(torch.tensor(sc).exp()))})
    return rows


def extract_code(text: str, entry_point: str | None) -> str:
    body = text.split("```")[0] if "```" in text else text
    try:
        from evalplus.sanitize import sanitize

        return sanitize(body, entry_point)
    except Exception:
        return body


def pad_samples(samples_path: Path, all_ids: list[str]) -> tuple[Path, set[str]]:
    """EvalPlus 0.3.1 asserts that every problem has a sample. For a partial run (--limit), write a copy padded
    with empty solutions for the missing problems; returns (path to evaluate, ids actually generated)."""
    rows = [json.loads(ln) for ln in samples_path.read_text().splitlines() if ln.strip()]
    have = {r["task_id"] for r in rows}
    missing = [t for t in all_ids if t not in have]
    if not missing:
        return samples_path, have
    padded = samples_path.with_name(samples_path.stem + "_padded.jsonl")
    padded.write_text("".join(json.dumps(r) + "\n" for r in rows + [{"task_id": t, "solution": ""} for t in missing]))
    return padded, have


def evalplus_ids(dataset: str) -> list[str]:
    from evalplus.data import get_human_eval_plus, get_mbpp_plus

    return list((get_human_eval_plus() if dataset == "humaneval" else get_mbpp_plus()).keys())


def execute_evalplus(samples_path: Path, dataset: str, parallel: int, all_ids: list[str] | None = None) -> dict:
    """Run EvalPlus on one samples file; returns per-task base/plus outcomes and pass@1 over the problems that
    were actually generated (padding for partial runs is excluded from the score)."""
    path, have = pad_samples(samples_path, all_ids if all_ids is not None else evalplus_ids(dataset))
    subprocess.run([sys.executable, "-m", "evalplus.evaluate", "--dataset", dataset, "--samples", str(path),
                    "--parallel", str(parallel), "--i_just_wanna_run"], check=True, input="Y\n", text=True)
    res = json.loads(path.with_name(path.stem + "_eval_results.json").read_text())
    per_task = {tid: {"base": r[0]["base_status"] == "pass",
                      "plus": r[0]["base_status"] == "pass" and r[0]["plus_status"] == "pass"}  # EvalPlus "+": both
                for tid, r in res["eval"].items() if tid in have}
    n = len(per_task)
    return {"n": n, "pass@1_base": sum(v["base"] for v in per_task.values()) / n,
            "pass@1_plus": sum(v["plus"] for v in per_task.values()) / n, "per_task": per_task}


def execute_lcb(rows: list[dict], problems: dict, parallel: int) -> dict:
    from edgecoder.eval.benchmarks import run_lcb

    with ThreadPoolExecutor(max_workers=parallel) as ex:
        res = list(ex.map(lambda r: run_lcb(problems[r["task_id"]], r["solution"]), rows))
    per_task = {r["task_id"]: {"pass": o["pass"], "reason": o.get("reason"),
                               "contest_id": problems[r["task_id"]]["contest_id"],
                               "difficulty": problems[r["task_id"]]["difficulty"]} for r, o in zip(rows, res, strict=True)}
    n = len(per_task)
    return {"n": n, "pass@1": sum(v["pass"] for v in per_task.values()) / max(n, 1), "per_task": per_task}


def score_inline(dname: str, rows: list[dict]) -> dict:
    n = len(rows)
    per = {r["task_id"]: {"correct": bool(r["correct"])} for r in rows}
    return {"n": n, "accuracy": sum(v["correct"] for v in per.values()) / max(n, 1), "per_task": per}


# ---- recovery -----------------------------------------------------------------------------------
def recovery_examples(tok, rspec: dict, eval_texts: dict, smoke: bool):
    from edgecoder.eval.benchmarks import _rank, overlap_report
    from edgecoder.train.recovery import build_examples

    d = rspec["data"]
    if smoke:
        rows = [(f"Write a function returning {i}.", f"```python\ndef f():\n    return {i}\n```") for i in range(16)]
    else:
        from datasets import load_dataset

        ds = load_dataset(d["dataset"], split=d.get("split", "train"), revision=d["revision"], streaming=True)
        pool = [(ex[d.get("user_field", "instruction")], ex[d.get("assistant_field", "response")])
                for ex in ds.take(int(d.get("pool", 20000)))]
        pool.sort(key=lambda r: _rank(r[0], d.get("salt", "edgecoder-v1")))
        rows = pool[: int(d["n_examples"]) + int(d.get("overlap_margin", 500))]
    rep = overlap_report([], {}) if smoke else None
    if not smoke and d.get("decontaminate", True):
        from edgecoder.eval.benchmarks import ngrams

        bank = set()
        for t in eval_texts.values():
            bank |= ngrams(t, 13)
        kept = [r for r in rows if not (ngrams(r[0] + "\n" + r[1], 13) & bank)]
        rep = {"pool_rows": len(rows), "dropped_overlapping": len(rows) - len(kept)}
        rows = kept
    rows = rows[: int(d.get("n_examples", len(rows)))]
    return build_examples(tok, rows, int(d.get("max_len", 1024))), rep


def eval_texts_of(problems: dict) -> dict:
    out = {}
    for dname, probs in problems.items():
        for tid, p in probs.items():
            if dname in CODE_SETS:
                out[tid] = p["prompt"] + "\n" + p.get("canonical_solution", "")
            elif dname == "lcb":
                out[tid] = p["content"]
            elif dname == "gsm8k":
                out[tid] = p["question"]
    return out


# ---- main ---------------------------------------------------------------------------------------
def tar_out(out: Path) -> None:
    tmp = Path(f"{out}.tar.gz.part")
    with tarfile.open(tmp, "w:gz") as t:
        t.add(out, arcname=out.name)
    tmp.replace(f"{out}.tar.gz")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="job config: YAML file path, or inline JSON")
    ap.add_argument("--out", default="/content/task_eval")
    ap.add_argument("--install", metavar="EDGECODER_REF", help="pip-install pinned deps + edgecoder at this git ref")
    ap.add_argument("--execute", action="store_true", help="run EvalPlus / LCB tests (isolated VM only)")
    ap.add_argument("--smoke", action="store_true", help="tiny random model, synthetic prompts, no execution")
    ap.add_argument("--limit", type=int, help="first N problems per dataset (pilot runs)")
    ap.add_argument("--variants", help="comma-separated subset of variant names to run (default: all, in order)")
    ap.add_argument("--time-budget-min", type=float, help="do not start a variant after this many minutes")
    a = ap.parse_args()
    if a.install:
        install(a.install)

    import torch
    import yaml

    from edgecoder.routing.patch import RoutingController
    from edgecoder.routing.policies import FixedK, NativeTopK, PolicyConfig
    from edgecoder.tracking import Run

    t_start = time.time()
    # --config is a file path locally; remote launchers pass the config inline (only the script is uploaded)
    cfg = yaml.safe_load(Path(a.config).read_text()) if Path(a.config).exists() else json.loads(a.config)
    args = argparse.Namespace(batch_size=cfg.get("batch_size", 16), union_ns=cfg.get("union_ns", [1, 2, 4, 6, 8, 16, 32]),
                              record_routing=cfg.get("record_routing", True), cfg=cfg, smoke=a.smoke)
    budget_min = a.time_budget_min or cfg.get("time_budget_min")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    run = Run(cfg.get("experiment_id", "task_eval") + ("-smoke" if a.smoke else ""), cfg, root=out / "runs")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(cfg.get("seed", 0))

    from transformers import AutoModelForCausalLM, AutoTokenizer

    m = cfg["model"]
    if a.smoke:
        import transformers

        tok = AutoTokenizer.from_pretrained(m["smoke_tokenizer"], revision=m.get("smoke_tokenizer_revision"))
        c = getattr(transformers, m["smoke_config_class"])(**m["smoke_config"], vocab_size=len(tok))
        model = AutoModelForCausalLM.from_config(c).eval()
        args.batch_size = 2
    else:
        tok = AutoTokenizer.from_pretrained(m["repo"], revision=m["revision"])
        kw = {"experts_implementation": m["experts_implementation"]} if m.get("experts_implementation") else {}
        model = AutoModelForCausalLM.from_pretrained(m["repo"], revision=m["revision"], dtype=torch.bfloat16,
                                                     device_map=device, **kw).eval()
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model.to(device)
    ctl = RoutingController(model, NativeTopK())
    log(f"model ready on {device}: {ctl.n_layers} MoE layers x {ctl.n_experts} experts")

    problems = load_problems(cfg, a.limit or cfg.get("limit"), a.smoke)
    keep_masks, layer_k, ks_meta = ({}, {}, {})
    if cfg.get("keep_sets"):
        keep_masks, layer_k, ks_meta = build_keep_sets(model, tok, ctl, cfg["keep_sets"], device, a.smoke)
        (out / "keep_sets.json").write_text(json.dumps(ks_meta))
        run.log({"stage": "keep_sets", "digests": ks_meta["digests"], "skipped": ks_meta["skipped"],
                 "protected_per_layer": ks_meta["protected_per_layer"], "jaccard": ks_meta["jaccard"]})
        if cfg.get("contamination_check") and not a.smoke:
            from edgecoder.eval.benchmarks import overlap_report

            calib_txt = []
            for srcs in cfg["keep_sets"]["calib_sources"].values():
                with contextlib.suppress(KeyError):
                    calib_txt += [tok.decode(w) for w in calib_windows(tok, srcs, cfg["keep_sets"], 0, False)]
            rep = overlap_report(calib_txt, eval_texts_of(problems))
            (out / "contamination_calib.json").write_text(json.dumps(rep))
            log(f"calibration/eval 13-gram overlap: {len(rep['overlapping'])} eval items")

    names = list(cfg["variants"])
    if a.variants:
        want = a.variants.split(",")
        unknown = [v for v in want if v not in cfg["variants"]]
        if unknown:
            raise SystemExit(f"unknown variants: {unknown}")
        names = [v for v in names if v in want]
    parallel = max(1, (os.cpu_count() or 4) - 2)
    pool = ThreadPoolExecutor(max_workers=1)  # code execution runs in the background, one file at a time
    pending: dict[tuple[str, str], object] = {}
    summary: dict = {}
    model_modified = False
    last_variant_s = 0.0
    for name in names:
        spec = cfg["variants"][name]
        elapsed = (time.time() - t_start) / 60
        if budget_min and elapsed + last_variant_s / 60 > budget_min:
            log(f"time budget: skipping {name} and later variants ({elapsed:.1f} min used)")
            summary[name] = {"skipped": "time_budget"}
            continue
        if model_modified and not spec.get("after_merge_ok"):
            summary[name] = {"skipped": "weights modified by an earlier merged-adapter variant"}
            log(f"skip {name}: weights modified")
            continue
        if spec.get("keep_set") and spec["keep_set"] not in keep_masks:
            summary[name] = {"skipped": ks_meta.get("skipped", {}).get(spec["keep_set"], "expert subset missing")}
            log(f"skip {name}: expert subset {spec['keep_set']} unavailable")
            continue
        tv = time.time()
        policy = PolicyConfig(spec.get("policy", "native"), spec.get("params", {})).build()
        if spec.get("mask_bypass"):
            from edgecoder.routing.policies import MaskBypass

            policy = MaskBypass(policy, float(spec["mask_bypass"]["min_kept_mass"]))
        ctl.set_policy(policy)
        lpol = None
        if spec.get("layer_k"):
            ks_ = layer_k[spec["layer_k"]]
            renorm = spec.get("params", {}).get("renorm", False)
            lpol = {li: FixedK(k=int(k), renorm=renorm) for li, k in enumerate(ks_)}
        set_layer_policies(ctl, lpol)
        ctl.set_expert_masks(keep_masks[spec["keep_set"]] if spec.get("keep_set") else None)
        log(f"variant {name}")
        res: dict = {"usage": {}, "tasks": {}}
        rec = None
        if spec.get("recovery"):
            from edgecoder.train.recovery import Recovery

            rspec = cfg["recovery"][spec["recovery"]]
            examples, rep = recovery_examples(tok, rspec, eval_texts_of(problems), a.smoke)
            if a.smoke:
                rspec = {**rspec, "steps": 2, "micro_batch": 2, "grad_accum": 1, "grad_checkpointing": False}
            rec = Recovery(model, ctl, rspec, log=log)
            tr = rec.train(tok, examples, device)
            res["recovery"] = {k: v for k, v in tr.items()} | {"data": rep, "n_examples": len(examples)}
            vdir0 = out / "variants" / name
            vdir0.mkdir(parents=True, exist_ok=True)
            torch.save(rec.trained_state(), vdir0 / "trained_state.pt")
            model_modified = model_modified or bool(rec.loras)
        samples, usage = run_variant(model, tok, ctl, problems, spec, None, args, device)
        if hasattr(policy, "bypass_rate"):
            usage["mask_bypass_rate"] = policy.bypass_rate()
        if lpol:
            usage["layer_k"] = layer_k[spec["layer_k"]]
        res["usage"] = usage
        if rec is not None and "router" in rec.params and not rec.loras:
            rec.restore_router()  # router-only arms leave the base weights untouched for later variants
        vdir = out / "variants" / name
        vdir.mkdir(parents=True, exist_ok=True)
        for dname, rows in samples.items():
            p = vdir / f"{dname}_samples.jsonl"
            p.write_text("".join(json.dumps(r) + "\n" for r in rows))
            if dname in ("mmlu", "gsm8k"):
                res["tasks"][dname] = score_inline(dname, rows)
            elif a.execute and not a.smoke:
                if dname in CODE_SETS:
                    pending[(name, dname)] = pool.submit(execute_evalplus, p, dname, parallel)
                elif dname == "lcb":
                    pending[(name, dname)] = pool.submit(execute_lcb, rows, problems["lcb"], parallel)
        (vdir / "result.json").write_text(json.dumps(res))
        run.log({"stage": "variant", "variant": name, **{k: v for k, v in res.items() if k != "tasks"},
                 "tasks": res["tasks"]})
        summary[name] = {"usage": {k: v for k, v in usage.items() if k != "rho_per_layer"},
                         "tasks": {d: {k: v for k, v in r.items() if k != "per_task"} for d, r in res["tasks"].items()},
                         "keep_set_digest": ks_meta.get("digests", {}).get(spec.get("keep_set")),
                         "wall_s": round(time.time() - tv, 1)}
        last_variant_s = time.time() - tv
        log(json.dumps(summary[name]))
        (out / "summary.json").write_text(json.dumps(summary, indent=2))
        tar_out(out)
    for (vname, dname), fut in pending.items():
        try:
            r = fut.result()
        except Exception as e:  # keep going: one failed execution must not lose the other results
            r = {"error": repr(e)}
        (out / "variants" / vname / f"{dname}_exec.json").write_text(json.dumps(r))
        summary[vname].setdefault("tasks", {})[dname] = {k: v for k, v in r.items() if k != "per_task"}
        run.log({"stage": "execution", "variant": vname, "dataset": dname, **r})
    pool.shutdown()
    summary["_meta"] = {"wall_min": round((time.time() - t_start) / 60, 2), "variants_requested": names}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    run.finish(summary)
    tar_out(out)
    log(f"done: {out}.tar.gz")
    return 0


if __name__ == "__main__":
    sys.exit(main())
