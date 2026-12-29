# SOTA EdgeCoder

Independent research on running **frontier-scale Mixture-of-Experts coding models on a single
consumer machine**. The levers studied are:

- **Expert pruning:** domain-specific removal of experts.
- **Adaptive routing:** a runtime-selectable number of active experts.
- **Mixed-precision quantization:** different bit widths for different weights.
- **Memory placement:** which weights stay resident and which are offloaded.
- **Speculative decoding:** fast drafting checked by the full model.
- **Recovery training:** post-training that restores capability after compression.

The goal is the best **coding intelligence per unit of memory bandwidth and compute**, measured
honestly.

> **Status: early research.** Nothing here is a released model, and no speed or quality target
> below has been achieved yet. Numbers in this repository are either (a) verified facts about
> public artifacts, with their sources, or (b) outputs of models and experiments whose method and
> configuration are included. Each number says which it is.

## Why this is hard

The flagship candidate is **DeepSeek-V4.1-Flash-1214** (MIT). Its native checkpoint is
**475 GiB**. That splits into 269 GiB of MXFP4 routed experts, 189 GiB of Engram n-gram memory
tables and ≈ 17 GiB of everything else. It activates ≈ 16B parameters per token. The full
inventory, measured from the checkpoint's safetensors headers, is in
[`docs/architecture/deepseek_v41_flash_1214.md`](docs/architecture/deepseek_v41_flash_1214.md).

Fitting this into a 256 GB unified-memory machine while keeping coding quality, long context
(≥ 500K tokens) and high decode speed is a coupled optimization over:

- which experts stay, and at what precision
- how many experts each token activates
- where Engram lives (RAM or SSD)
- how speculative drafting interacts with all of the above

## Research targets (aspirational, not achieved)

| Target | Notes |
|---|---|
| Mac Studio M5 Ultra 256 GB as the first device | Bandwidth- and capacity-bound |
| 250–300 tok/s for a single agent | Must hold at ~500K context, not only at short context |
| > 500 tok/s aggregate across useful concurrent agents | Aggregate and single-stream speeds are reported separately |
| ≥ 500K context (1M stretch) | Context support and speed at that context are separate claims |

A roofline feasibility model ([`src/edgecoder/feasibility`](src/edgecoder/feasibility)) checks
these targets against memory bandwidth, capacity, expert-union growth under speculative
verification, KV-cache size and SSD limits. Its device parameters are calibrated against public
third-party measurements; see `configs/hardware/`.

## What is in the repository

| Path | Contents |
|---|---|
| `src/edgecoder/arch` | Inventories any HF safetensors checkpoint by fetching headers over HTTP range requests, with no weight download |
| `src/edgecoder/feasibility` | Decode/prefill roofline: expert-union model (popularity skew + temporal locality), speculative decoding, KV cache, Engram-on-SSD IOPS, memory plans |
| `src/edgecoder/routing` | Pluggable routing policies (fixed-k, top-p, threshold, entropy budget), with explicit renormalization semantics, expert masks and routing recorders. Patched into Hugging Face `transformers` MoE models at runtime. |
| `src/edgecoder/runtime/streamed.py` | Layer-streamed executor for running MoE checkpoints larger than RAM on a CPU, exactly. Several routing variants share one pass over the weights. |
| `src/edgecoder/eval/fidelity.py` | Output-distribution fidelity (top-K KL, top-1 agreement, ΔNLL with standard errors) |
| `src/edgecoder/data/sources.py` | Calibration/evaluation sources pinned to dataset revisions, with deterministic split hashing |
| `src/edgecoder/compute` | Compute-provider abstraction (local, Google Colab CLI) with an append-only CU ledger and hard budget enforcement |
| `configs/` | Model specs (exact parameter counts), hardware specs (with sources and verification flags), experiment configs, compute rates |
| `experiments/` | Pre-registered experiment protocols |
| `docs/` | Architecture facts, methodology, prior-art matrix, decision records |
| `.claude/`, `CLAUDE.md`, `AGENTS.md` | Agent workflows used to run the project reproducibly |

## Quick start

```bash
uv venv && source .venv/bin/activate
uv pip install -e ".[ml,dev]"          # CPU-only torch is enough for the test suite
pytest -q -m "not network"             # unit tests (tiny random MoE models, no downloads)

# Inventory a checkpoint without downloading it
edgecoder-inventory deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --revision 1589ebaad349c28fa53ee02584ff0b48c1728522 --out artifacts/dsv41_1214_inventory.json

# Feasibility model for a device/model pair
edgecoder-feasibility --hardware mac_studio_m5_ultra_256gb --model deepseek_v41_flash_1214
```

## Scientific standards

Each experiment records:

- its hypothesis and baseline
- exact model and dataset revisions, package versions, hardware, config and seeds
- compute used
- raw results and their interpretation

Calibration, validation and held-out evaluation data are kept separate. Negative results are
recorded. See [`docs/research/methodology.md`](docs/research/methodology.md).

## Licensing and attribution

- **This repository's code and docs:** Apache License 2.0 ([`LICENSE`](LICENSE)).
- **Third-party models and datasets** keep their own licenses and are **not** relicensed by this
  repository. See [`NOTICE`](NOTICE).
- **Not distributed here:** model weights and datasets.
