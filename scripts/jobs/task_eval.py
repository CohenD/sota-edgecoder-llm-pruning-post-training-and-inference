#!/usr/bin/env python
"""Task-level evaluation of routing variants (active-expert policies, expert keep-sets) on an HF MoE.

A self-contained job script: it runs unchanged on a fresh remote VM (via edgecoder.compute, e.g.
`colab run`) or locally. For every variant it:
  1. generates greedy solutions for HumanEval+ / MBPP+ (EvalPlus prompts, instruct style),
  2. records routing for every generated token (decode-time union curves, locality, active experts),
  3. executes the solutions with EvalPlus (only when --execute is given; on an isolated VM).
Everything is written under --out (one JSON summary + per-variant samples / routing stats) and
tarred to <out>.tar.gz for download.

Smoke test (CPU, tiny random model, no downloads of weights, no code execution):
  python scripts/jobs/task_eval.py --config configs/experiments/g001_task_eval_minicpm5.yaml --smoke
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tarfile
import time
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


def install(edgecoder_ref: str) -> None:
    pkgs = [*PINNED, f"edgecoder @ git+{REPO}@{edgecoder_ref}"]
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *pkgs])


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_problems(datasets: list[str], limit: int | None, smoke: bool) -> dict[str, dict]:
    if smoke:  # tiny synthetic problems; no network, never executed
        return {"humaneval": {f"Smoke/{i}": {"task_id": f"Smoke/{i}", "prompt": f"def f{i}(x):\n    \"\"\"Return x+{i}.\"\"\"\n",
                                             "entry_point": f"f{i}"} for i in range(3)}}
    from evalplus.data import get_human_eval_plus, get_mbpp_plus

    getters = {"humaneval": get_human_eval_plus, "mbpp": get_mbpp_plus}
    out = {}
    for d in datasets:
        probs = getters[d]()
        keys = sorted(probs)[:limit] if limit else sorted(probs)
        out[d] = {k: probs[k] for k in keys}
    return out


def build_prompt(tok, problem: dict) -> str:
    msg = f"{INSTRUCTION}\n```python\n{problem['prompt'].strip()}\n```"
    chat = [{"role": "user", "content": msg}]
    try:
        text = tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except Exception:
        text = tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
    return text + RESPONSE_PREFIX + "\n```python\n"


def calibration_masks(model, tok, ctl, spec: dict, device, smoke: bool) -> dict:
    """Per-layer keep-masks from router mass on calibration windows (calib split only)."""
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


def run_variant(model, tok, ctl, problems, policy, masks, args, device):
    import numpy as np
    import torch

    from edgecoder.routing import stats as rs

    ctl.set_policy(policy)
    ctl.set_expert_masks(masks)
    samples, all_streams = {}, {}
    active_sum, active_n, mass_sum, n_gen_tokens = 0.0, 0, 0.0, 0
    t0 = time.time()
    tok.padding_side = "left"
    for dname, probs in problems.items():
        items = list(probs.values())
        samples[dname] = []
        for i in range(0, len(items), args.batch_size):
            batch = items[i:i + args.batch_size]
            enc = tok([build_prompt(tok, p) for p in batch], return_tensors="pt", padding=True,
                      add_special_tokens=False).to(device)
            ctl.reset_records()
            with torch.inference_mode(), ctl.recording_into():
                out = model.generate(**enc, max_new_tokens=args.max_new_tokens, do_sample=False,
                                     pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
            gen = out[:, enc["input_ids"].shape[1]:]
            lengths = []
            for b, p in enumerate(batch):
                g = gen[b].tolist()
                n = next((j + 1 for j, t in enumerate(g) if t == tok.eos_token_id), len(g))
                lengths.append(n)
                text = tok.decode(g[:n], skip_special_tokens=True)
                samples[dname].append({"task_id": p["task_id"], "raw": text,
                                       "solution": extract_code(text, p.get("entry_point"))})
            n_gen_tokens += sum(lengths)
            for li, s in decode_streams(ctl, lengths).items():
                all_streams.setdefault(li, []).extend((i, a) for i, a, _ in s)
                for _, act, mk in s:
                    active_sum += float(act.sum())
                    active_n += act.shape[0]
                    if mk is not None:
                        mass_sum += float(mk.float().sum())
            log(f"  {dname} {i + len(batch)}/{len(items)}")
    wall = time.time() - t0
    E = ctl.n_experts
    union = {}
    rho = []
    for li, streams in sorted(all_streams.items()):
        union[li] = rs.union_curve_ragged(streams, ns=tuple(args.union_ns))
        cat_i = torch.cat([s[0] for s in streams]) if streams else None
        if cat_i is not None and cat_i.numel():
            cat_a = torch.cat([s[1] for s in streams])
            counts = rs.frequency(cat_i, cat_a, E)
            rho.append(rs.fit_locality(union[li], counts, cat_i.shape[0])["rho"])
    n_layers = max(len(all_streams), 1)
    usage = {
        "mean_active_experts": active_sum / max(active_n, 1),
        "mean_mass_kept": mass_sum / max(active_n, 1),
        "union_curve_mean": {n: float(np.mean([u[n] for u in union.values() if n in u]))
                             for n in args.union_ns if any(n in u for u in union.values())},
        "rho_mean": float(np.mean(rho)) if rho else None,
        "rho_per_layer": rho,
        "generated_tokens": n_gen_tokens,
        "wall_s": wall,
        "gen_tok_per_s": n_gen_tokens / wall if wall else None,
        "layers_recorded": n_layers,
    }
    return samples, usage


def extract_code(text: str, entry_point: str | None) -> str:
    body = text.split("```")[0] if "```" in text else text
    try:
        from evalplus.sanitize import sanitize

        return sanitize(body, entry_point)
    except Exception:
        return body


def execute(samples_path: Path, dataset: str, parallel: int) -> dict:
    """Run EvalPlus on one samples file; returns per-task base/plus outcomes and pass@1."""
    subprocess.run([sys.executable, "-m", "evalplus.evaluate", "--dataset", dataset, "--samples", str(samples_path),
                    "--parallel", str(parallel), "--i_just_wanna_run"], check=True, input="Y\n", text=True)
    res = json.loads(samples_path.with_name(samples_path.stem + "_eval_results.json").read_text())
    per_task = {tid: {"base": r[0]["base_status"] == "pass",
                      "plus": r[0]["base_status"] == "pass" and r[0]["plus_status"] == "pass"}  # EvalPlus "+": both
                for tid, r in res["eval"].items()}
    n = len(per_task)
    return {"n": n, "pass@1_base": sum(v["base"] for v in per_task.values()) / n,
            "pass@1_plus": sum(v["plus"] for v in per_task.values()) / n, "per_task": per_task}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="job config: YAML file path, or inline JSON")
    ap.add_argument("--out", default="/content/task_eval")
    ap.add_argument("--install", metavar="EDGECODER_REF", help="pip-install pinned deps + edgecoder at this git ref")
    ap.add_argument("--execute", action="store_true", help="run EvalPlus (isolated VM only)")
    ap.add_argument("--smoke", action="store_true", help="tiny random model, synthetic prompts, no execution")
    ap.add_argument("--limit", type=int, help="first N problems per dataset (pilot runs)")
    a = ap.parse_args()
    if a.install:
        install(a.install)

    import torch
    import yaml

    from edgecoder.routing.patch import RoutingController
    from edgecoder.routing.policies import NativeTopK, PolicyConfig
    from edgecoder.tracking import Run

    # --config is a file path locally; remote launchers pass the config inline (only the script is uploaded)
    cfg = yaml.safe_load(Path(a.config).read_text()) if Path(a.config).exists() else json.loads(a.config)
    args = argparse.Namespace(batch_size=cfg.get("batch_size", 16), max_new_tokens=cfg.get("max_new_tokens", 768),
                              union_ns=cfg.get("union_ns", [1, 2, 4, 6, 8, 16, 32]))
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
        args.max_new_tokens, args.batch_size = 8, 2
    else:
        tok = AutoTokenizer.from_pretrained(m["repo"], revision=m["revision"])
        model = AutoModelForCausalLM.from_pretrained(m["repo"], revision=m["revision"], dtype=torch.bfloat16,
                                                     device_map=device).eval()
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model.to(device)
    ctl = RoutingController(model, NativeTopK())
    log(f"model ready on {device}: {ctl.n_layers} MoE layers x {ctl.n_experts} experts")

    problems = load_problems(cfg.get("datasets", ["humaneval", "mbpp"]), a.limit or cfg.get("limit"), a.smoke)
    keep_masks = calibration_masks(model, tok, ctl, cfg["keep_sets"], device, a.smoke) if cfg.get("keep_sets") else {}

    summary = {}
    for name, spec in cfg["variants"].items():
        policy = PolicyConfig(spec.get("policy", "native"), spec.get("params", {})).build()
        masks = keep_masks[spec["keep_set"]] if spec.get("keep_set") else None
        log(f"variant {name}")
        samples, usage = run_variant(model, tok, ctl, problems, policy, masks, args, device)
        vdir = out / "variants" / name
        vdir.mkdir(parents=True, exist_ok=True)
        res = {"usage": usage, "tasks": {}}
        for dname, rows in samples.items():
            p = vdir / f"{dname}_samples.jsonl"
            p.write_text("".join(json.dumps(r) + "\n" for r in rows))
            if a.execute and not a.smoke:
                res["tasks"][dname] = execute(p, dname, parallel=os.cpu_count() or 4)
        run.log({"stage": "variant", "variant": name, **res})
        summary[name] = {"usage": {k: v for k, v in usage.items() if k != "rho_per_layer"},
                         "tasks": {d: {k: v for k, v in r.items() if k != "per_task"} for d, r in res["tasks"].items()}}
        log(json.dumps(summary[name]))
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    run.finish(summary)
    with tarfile.open(f"{out}.tar.gz", "w:gz") as t:
        t.add(out, arcname=out.name)
    log(f"done: {out}.tar.gz")
    return 0


if __name__ == "__main__":
    sys.exit(main())
