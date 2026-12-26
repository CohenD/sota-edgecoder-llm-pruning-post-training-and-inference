# MLX memory-bandwidth microbenchmarks (Apple silicon)

Small, self-contained benchmarks for the question that dominates MoE decoding on unified-memory Macs: **how
many bytes per second does the GPU actually stream through the kernels a decoder uses?** They need only
`mlx` and the Python standard library. Nothing here depends on any particular model or on the rest of this
repository; you can copy this directory anywhere.

Status: written against the MLX 0.32.x Python API, checked with `python -m py_compile`, `ruff`, and a plumbing
test against a numpy stand-in for `mlx.core` (which exercises shapes and control flow, not MLX itself). **It has not yet been run on Apple-silicon hardware.** Run `check` first: it verifies every MLX call
numerically before any timing is trusted.

## What is measured

| subcommand | what it times | reported |
|---|---|---|
| `read` | integer reduction over a large buffer: a read roofline with no dequantization | GB/s |
| `dense` (a) | a chain of `[d x d]` matmuls over a weight set, one token (M = 1), at bf16, affine 8/4/3/2-bit (group 64), a mixed 4/3/2-bit set, and MXFP4 if your MLX supports it | ms per pass, GB/s, tok/s-equivalent, bits/weight |
| `gather` (a/b) | SwiGLU-shaped expert layers using `gather_qmm`: each token picks k of N experts per layer | same, with GB counted over the **union** of experts touched |
| `dequant` (c) | the same packed weights four ways: raw read, `quantized_matmul`, bf16 matmul, `dequantize` then matmul | GB/s and ratio to the read roofline |
| `verify` (d) | speculative-verify-shaped batches of M = 1..8 tokens, dense and gathered | ms per pass, `kappa_vs_M1` = t(M) / t(1), union per layer |

Definitions:
- **GB/s** = bytes stored for the weights read in one pass (packed codes + scales + biases) / seconds per pass.
- **tok/s-equivalent** = tokens processed per pass / seconds per pass, i.e. the decode rate of a model whose
  per-step weight reads equal this weight set. It is not the speed of any real model.
- **kappa_vs_M1**: how much longer a pass takes when it processes M tokens instead of 1 over the same weights.
  1.0 means verifying M tokens costs the same as decoding one (the ideal case for speculative decoding).
- For `gather`, the union of experts touched across the M tokens is reported per layer, along with
  `naive_GB_if_no_reuse` (the bytes if no expert were shared between tokens).
- Times are the minimum over interleaved rounds. Median and coefficient of variation (`cv`) are also recorded.
  Interleaving spreads thermal drift across the variants instead of penalising whichever runs last.

Not measured: attention, KV cache, SSD streaming, end-to-end model speed, accuracy.

## Running it (MacBook Pro M2 Max, 32 GB)

Requirements: macOS 14 or later, Python 3.10+, about 8 GB of free memory, 15-30 minutes (unmeasured
estimate).

```bash
# 1. a fresh virtual environment with the pinned MLX version
cd bench/mlx                      # or wherever you copied this directory
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. conditions: plug in the charger, turn Low Power Mode off, quit other heavy apps
#    (browsers with video, IDE indexers). Leave the machine alone while it runs.

# 3. environment record and numerical self-check (must end with "CHECK PASSED")
python membench.py env   --out m2max_results.jsonl
python membench.py check --out m2max_results.jsonl

# 4. the full suite, default sizes (2 GB bf16-equivalent dense set; 8 layers x 128 experts, top-8)
python membench.py all --out m2max_results.jsonl 2>&1 | tee m2max_run1.txt

# 5. repeat once to see run-to-run spread (thermal state differs between runs)
python membench.py all --out m2max_results.jsonl 2>&1 | tee m2max_run2.txt
```

Optional variants (each appends to the same file):

```bash
# larger dense set: checks that numbers are not inflated by on-chip caches
python membench.py dense --gb 4 --out m2max_results.jsonl

# expert reuse between neighbouring tokens (0 = independent routing, the worst case)
python membench.py verify --overlap 0.4 --out m2max_results.jsonl

# sorted-index kernel path for gathered experts, finer batch sweep
python membench.py verify --sort --batch 1,2,3,4,5,6,7,8 --out m2max_results.jsonl

# a different expert shape, e.g. 64 experts, top-4, wider experts
python membench.py gather --experts 64 --topk 4 --dff 1408 --expert-d 2048 --out m2max_results.jsonl
```

Send back `m2max_results.jsonl` and the two `.txt` logs. The JSON lines include the MLX version, macOS version,
chip name and wired-memory limit, so a result is self-describing.

You do not need to change `iogpu.wired_limit_mb` for the default sizes. If you raise `--gb` above about 8,
expect swapping on a 32 GB machine, and the numbers stop meaning anything.

## Smoke test without a GPU

`python membench.py all --smoke --cpu` runs tiny shapes on MLX's CPU device. It checks that the code runs; its
timings say nothing about GPU bandwidth.

## Reading the results

- The M2 Max's nominal memory bandwidth is 400 GB/s (Apple). A public reference point for realised bandwidth on
  this chip is the llama.cpp Apple-silicon table (https://github.com/ggml-org/llama.cpp/discussions/4167; build
  8e672ef). Llama-2-7B F16 (12.55 GiB) decodes at 24.65 tok/s on the 38-core M2 Max, which is about 330 GB/s.
  Q4_0 (3.56 GiB) decodes at 65.95 tok/s, about 250 GB/s. Those numbers come from a different runtime and include
  attention and per-token overheads, so they are a sanity range, not a target.
- `dense` bf16 vs `read`: how close plain matmul gets to the read roofline.
- `dense` q4/q3/q2 vs bf16: whether low-bit kernels keep the same GB/s. If GB/s falls as bits fall, the kernel is
  limited by dequantization or launches, not memory, and fewer bits buy less speed than their byte count suggests.
- `gather` GB/s vs `dense` at the same bits: the efficiency cost of reading scattered experts. Small experts and
  few layers expose per-kernel launch overhead.
- `verify` `kappa_vs_M1`: the multi-token verify cost. Speculative decoding gains roughly tokens accepted per
  pass / kappa, and for experts also / (union growth).

## Files

- `membench.py`: the command-line benchmarks.
- `_common.py`: timing (interleaved rounds, `mx.synchronize`), environment capture, and wrappers for
  `quantize` / `quantized_matmul` / `gather_qmm` that handle the affine (3 outputs) and MXFP4 (2 outputs)
  return arities.
- `requirements.txt`: the pinned MLX version.

License: Apache-2.0, as for the rest of this repository.
