# Errata for catalogued Orchestra skills (long form)

**Scope.** This file gives errors and stale APIs in the Orchestra-Research/AI-research-SKILLs skills that are
added to the on-demand catalog with an ERRATA note (see `manifest.yaml`). Each row gives:
- the upstream location (file:line at the pinned commit)
- what the skill says, paraphrased
- the correction
- the primary source that was opened for this review

**Labels.**
- **INFERRED** means I derived it from the cited source and show the arithmetic or reasoning.
- **UNVERIFIED** means suspected but not sourced.

Skills marked "spot-checked" in `catalog_index.md` had a danger scan only, with no line-level verification, and are not listed here.

**Sources verified on 2026-12-16.**

Skill source:
- Orchestra-Research/AI-research-SKILLs @ `773a52944ba4747a18bd4ae9ade53fff041adcbc`. All `L<n>` refer to that skill's `SKILL.md` unless a file is named.

Code (read only, never executed):

| Repo | Commit |
|---|---|
| locuslab/wanda | `8e8fc87b4a2f9955baa7e76e64d5fce7fa8724a6` |
| IST-DASLab/sparsegpt | `147d2159dc4f3e9f73e47b32c04d7b3708f44436` |
| vllm-project/vllm | `2bb0055ea8eb580baa5d77daab5cf565b9c191c7` |
| sgl-project/sglang | `e7ff651c693ba4dcad6fb39dea157f1bbfaf5886` |
| ggml-org/llama.cpp | `e24105dc935c74598eb405540d3b7b37a68df1c3` |
| huggingface/trl | `b292ec4183b13bc8bfc0628df7a3fa5f8486deb2` (1.21.0.dev0) |
| huggingface/transformers | `c80967434387f78418780fc33d63c1873ab99c4a` (5.28.0.dev0) |
| huggingface/peft | `bf1ff3a1460d82c3cee9d8999425a19e3a97e620` |
| mobiusml/hqq | `a658cda516b2f755d7afef848b58651202eb2a48` |
| arcee-ai/mergekit | `add55c029182bbbc6f45b8867eee160ff0195bfe` |
| NVIDIA/Megatron-LM | `50843e027dbcab70b3593188f3add92f37fc3208` |
| PyTorch | 2.15.0+cpu wheel source (`torch/nn/functional.py`, `torch/backends/cuda/__init__.py`) |

Papers (arXiv, cited by the paper's own section, table and equation numbers):

| Paper | arXiv |
|---|---|
| Mixtral | 2401.04088 |
| ST-MoE | 2202.08906 |
| DeepSeek-V3 | 2412.19437v2 |
| Wanda | 2306.11695 |
| MiniLLM | 2306.08543v6 |
| GKD | 2306.13649 |
| Leviathan et al. speculative decoding | 2211.17192 |
| Medusa | 2401.10774v3 |
| Llama 2 | 2307.09288 |
| ALiBi | 2108.12409v2 |
| QLoRA | 2305.14314 |
| DeepSeekMath / GRPO | 2402.03300v3 |

Docs (fetched 2026-12-16):
- DeepSpeed MoE tutorial, https://www.deepspeed.ai/tutorials/mixture-of-experts/
- hao-ai-lab/LookaheadDecoding README
- TensorRT-LLM quick-start guide, https://nvidia.github.io/TensorRT-LLM/quick-start-guide.html (generated from commit d420e3d)
- https://github.com/AutoGPTQ/AutoGPTQ (archive notice)
- https://github.com/casper-hansen/AutoAWQ (archive notice)
- Dao-AILab/flash-attention README
- SAELens v6 migration guide, https://decoderesearch.github.io/SAELens/latest/migrating/
- NVIDIA-NeMo/Curator README

---

## 19-emerging-techniques/moe-training (quality C)

| Location | Skill says | Correction | Source |
|---|---|---|---|
| L20, L411-413 | Mixtral = "8 experts x 7B = 47B", active "2 x 7B = 13B" | 47B total / 13B active is correct, but not by that arithmetic. Only the FFN blocks are replicated; attention and embeddings are shared. | 2401.04088 abstract, §2.1 |
| L331-336 | Mixtral expert = 2-layer MLP with SiLU | Experts use SwiGLU (three matrices w1, w2, w3), K=2 | 2401.04088 §2.1. The skill's own `references/architectures.md:141-143` has w1/w2/w3. |
| L209-211 | z-loss encourages "lower entropy" | Router z-loss L_z = (1/B) Σ_i (log Σ_j e^{x_ij})² penalises large logits for numerical stability | 2202.08906 Eq. 5 |
| L220-271 | DeepSpeed MoE via a "moe" block in ds_config | MoE layers are built in code with `deepspeed.moe.layer.MoE(hidden_size, expert, num_experts, ep_size, k, use_residual, ...)`, and optimizer groups come from `create_moe_param_groups` | DeepSpeed MoE tutorial |
| L137 | top-k "k=1 or k=2" | Outdated: DeepSeek-V3 routes top-8 of 256 | 2412.19437 §4.2 |
| L433-441 | MoE needs "3-6x lower" LR | Unsourced | none found |
| L486-509 | `load_expert(idx)` with a tensor index | INFERRED bug: a 0-d tensor is used where an int key is needed | code reading |
| `references/architectures.md:292-306`, L220 | DeepSeek router = softmax over F.linear with a learned bias parameter | Affinity is s_{i,t} = Sigmoid(u_tᵀ e_i). Gates are normalised over the selected top-K. Bias b_i is added only for top-K selection (Eq. 16), is not a gradient-trained parameter, and is updated by ±γ per step. There is also a complementary sequence-wise balance loss (weight α), node-limited routing (≤ M nodes), and no token dropping. | 2412.19437 §2.1.2 Eqs. 12-20 |
| `references/architectures.md:197` | `num_shared_experts` "e.g., 2" | V3: 1 shared + 256 routed experts, expert intermediate 2048, 8 active, ≤4 nodes, γ=0.001, α=0.0001, 61 layers, hidden 7168 | 2412.19437 §4.2 |
| `references/architectures.md:383` | V3 = "Top-K, many, variable" | 256 routed, top-8 | 2412.19437 §4.2 |
| `references/architectures.md:241-286` | MLA as a plain low-rank KV projection | MLA also compresses queries (d_c' = 1536) and uses a decoupled, shared RoPE key k^R (d_h^R = 64). Only c^KV (d_c = 512) and k^R are cached. 128 heads × 128 dims. | 2412.19437 §2.1.1 Eqs. 1-11, §4.2 |
| `references/architectures.md:425` | Expert choice: "no token dropping" | UNVERIFIED | none opened |
| L316 | Switch-C ≈10B active | UNVERIFIED | none opened |
| `references/inference.md:82-166, 191, 214-228` | Throughput and latency tables | Unsourced | none found |
| `references/inference.md:197-200` | Mixtral target with a Qwen3-1.7B draft | UNVERIFIED pairing (different model families; never shown configured) | none |

## 19-emerging-techniques/model-pruning (quality C)

| Location | Skill says | Correction | Source |
|---|---|---|---|
| L82 | activation norm = `input[0].abs().mean(dim=0)` | Wanda uses the L2 norm of each input feature over all N·L calibration tokens. The code accumulates `scaler_row += ‖inp‖₂² / nsamples` and uses `sqrt(scaler_row)`. | wanda@8e8fc87 `lib/layerwrapper.py:35`, `lib/prune.py:166` |
| L112 | global `torch.quantile` threshold | Wanda compares weights per output row: it sorts along dim=-1 and prunes the lowest s% in each row | 2306.11695 §3; `lib/prune.py:176, 199` |
| L134-152 | `SparseGPT(model).prune(...)`-style model API | The reference code is per layer: `SparseGPT(layer)`, `add_batch(inp, out)`, `fasterprune(sparsity, prunen=0, prunem=0, blocksize=128, percdamp=.01)` | sparsegpt@147d215 `sparsegpt.py:17-19, 32, 48` |
| L37 | `pip install -e .` for sparsegpt | The repo has no setup.py or pyproject (file listing at the pin) | sparsegpt@147d215 tree |
| L223 | SparseGPT score = w² / diag(H) | w² / [H⁻¹]_jj², using the Cholesky factor of the damped inverse Hessian | `sparsegpt.py:96` |
| L415 | `pruned - original` on state dicts | INFERRED bug: dicts do not support `-` | Python semantics |
| L16, L418-420, L429-438, L475-485 | "<1% accuracy loss at 50%" | LLaMA-7B mean zero-shot: dense 59.99, magnitude 46.94, SparseGPT 54.94, Wanda 54.21 (≈ -5.8 points). WikiText ppl: dense 5.68, magnitude 17.29, SparseGPT 7.22, Wanda 7.26. At 2:4: Wanda 11.53, SparseGPT 11.00. | 2306.11695 Table 2, Table 3 |
| L197, L240, L482 | 2:4 → "2x speedup" | Matmul speed-up 1.54-1.63× (LLaMA-65B layers); end-to-end LLaMA-7B 1.24× (251 vs 312 ms) | 2306.11695 §4.3 Table 5 |
| `references/wanda.md:20-24, 81, 115` | Same norm and global-threshold errors. L128 contradicts L115 by saying per-output. | As above | as above |
| `references/wanda.md:188-211` | ppl 8.45 / 6.32 / 6.18; "2.0x on A100" | Do not match the paper (see Table 3, Table 5) | 2306.11695 |
| L112 | `torch.quantile` input-size limit | UNVERIFIED | none |

## 19-emerging-techniques/knowledge-distillation (quality C)

| Location | Skill says | Correction | Source |
|---|---|---|---|
| L118-132, L148-151, L222-230 | Labels "reverse KL" as mass-covering and computes it as teacher-to-student CE | Reverse KL = KL[q_θ ‖ p], with y sampled from the student (on-policy, policy-gradient), and is mode-seeking. Forward KL = KL[p ‖ q_θ] puts mass where p has mass. The L130 code is cross-entropy from teacher to student = forward KL + const. | 2306.08543 §2.1 Eq. 1 |
| L208 | soft loss = KL(student ‖ teacher) | `F.kl_div(log_q, p)` computes KL(p ‖ q) = KL(teacher ‖ student) | torch 2.15.0 `torch/nn/functional.py` kl_div docstring |
| L80, L343 | `reduction='batchmean'` on (B, T, V) | "batchmean divides only by the batch size", so the loss scales with T and includes padding positions (padding part INFERRED) | `torch/nn/functional.py:3425, 3459` |
| L330 | `compute_loss(self, model, inputs, return_outputs=False)` | Trainer calls `compute_loss(model, inputs, num_items_in_batch=...)`; INFERRED TypeError for this override | transformers@c809674 `src/transformers/trainer.py:2131` |
| L195 | softmax([3,2,1]/T=4) ≈ [0.42, 0.34, 0.24] | INFERRED: e^0.75 = 2.117, e^0.5 = 1.649, e^0.25 = 1.284; sum 5.050 → [0.419, 0.326, 0.254] | arithmetic |
| L410-415 | Student/teacher size-ratio rules | Unsourced | none |
| (missing) | No TRL path | TRL has an on-policy `DistillationTrainer` (generalised JSD loss) and `trl.experimental.gkd.GKDTrainer` | trl@b292ec4 `trl/trainer/distillation_trainer.py:239`, `trl/experimental/gkd/gkd_trainer.py:54`; 2306.13649 |

## 19-emerging-techniques/speculative-decoding (quality C)

| Location | Skill says | Correction | Source |
|---|---|---|---|
| L436-441 | `LLM(speculative_model=..., num_speculative_tokens=..., use_v2_block_manager=True)` | None of these kwargs exist at the pin. Use `speculative_config={...}` or `--speculative-config` JSON (also `--spec-method/--spec-model/--spec-tokens`). Methods include ngram, draft_model, suffix, eagle, eagle3, mtp. Fields: `num_speculative_tokens`, `model`, `method`. | vllm@2bb0055 `vllm/engine/arg_utils.py:1950-1961`; `vllm/config/speculative.py:113-123, 450, 453, 462` |
| L149-153, L156-176 | Accept if r < p/q, else stop | On rejection, sample from norm(max(0, p − q)). If all γ drafts are accepted, sample one extra token from the target. Only then is the output distributed as the target. Expected tokens per iteration (1 − α^{γ+1}) / (1 − α). | 2211.17192 §2.3, App. A.1, Eq. 1 (§3.1) |
| L117-140, L246-271 | `LookaheadDecoding(model, ...)` class | Real usage: `pip install lade`; `import lade; lade.augment_all(); lade.config_lade(LEVEL=5, WINDOW_SIZE=7, GUESS_SET_SIZE=7, DEBUG=0)`; env `USE_LADE=1`; then `model.generate`. README: "only support LLaMA yet"; claims 1.5-2.3×. | LookaheadDecoding README |
| L276 | Lookahead "works with any model" | Contradicted by the README (LLaMA only at time of fetch) | same |
| L192-196 | Medusa "head 1 predicts t+1" | The k-th head predicts position t+k+1. Head: p_t^(k) = softmax(W2 · (SiLU(W1 · h_t) + h_t)), W2 initialised from the LM head, W1 at zero. | 2401.10774v3 §2.1.1 |
| L304-325 | Train bare `nn.Linear` heads with target shift i+1 | Head 1 with shift i+1 duplicates the LM head (INFERRED from §2.1.1 indexing) | 2401.10774v3 §2.1.1 |
| L203, L283 | Medusa-2 2.3-3.6×; "Quality loss: none" | v3 abstract: 2.3-2.8×. Typical acceptance gives "similar generation quality", so it is not lossless. | 2401.10774v3 abstract, §1 |
| L336-348 | Medusa as `assistant_model` | INFERRED invalid: HF assisted generation expects a full causal LM as the assistant | transformers generation API |
| L463 | `references/draft_model.md` | File does not exist in the skill | skill tree |
| (missing) | No EAGLE / MTP | Not covered; see vLLM methods list above | vllm `speculative.py:113-123` |

## 19-emerging-techniques/long-context (quality B)

| Location | Skill says | Correction | Source |
|---|---|---|---|
| L141, L148 | Llama 2 original context 2048 | 4k (Llama 1: 2k); "doubled the context length" | 2307.09288 Table 1, §1 |
| L146-158, L349, L454, L458 | Set `model.config.rope_scaling = {...}` after loading | Current config key is `rope_parameters` with `rope_type`. A `rope_scaling` kwarg (and legacy "type") is accepted at config construction. RoPE init reads the config when the module is built, so set it on the config before `from_pretrained(config=...)` (post-load edit has no effect: INFERRED). | transformers@c809674 `src/transformers/modeling_rope_utils.py:52-66, 793-794, 1156` |
| `references/rope.md:308` | `"type": "ntk"` | Not a valid type. Init functions: linear, dynamic, yarn, longrope, llama3, proportional | `modeling_rope_utils.py:686-693` |
| L223-225, L255 | ALiBi extrapolation "unlimited / excellent" | Abstract: trained on 1024, extrapolates to 2048, 11% faster and 11% less memory than a sinusoidal model trained on 2048 | 2108.12409v2 abstract |
| L247 | PI "600× better stability" | UNVERIFIED (probably a ~600× smaller interpolation bound; PI paper not opened) | none |
| L168 | RoPE "enables length extrapolation" | UNVERIFIED overstatement | none |
| `references/fine_tuning.md:543-560` | `HfApi().upload_folder` | Policy, not an error: uploads only via publication-prep | repo policy |

## 19-emerging-techniques/model-merging (quality B)

| Location | Skill says | Correction | Source |
|---|---|---|---|
| L292-308 | `merge_method: moe` in a mergekit config | No such merge method. Use the separate `mergekit-moe` CLI with `base_model`, `gate_mode: hidden \| cheap_embed \| random`, `experts: [{source_model, positive_prompts}]`. | mergekit@add55c0 `pyproject.toml:46`, `docs/moe.md:1-27`, `mergekit/merge_methods/registry.py` |
| L64 | `python -m transformers.models.auto` | INFERRED: not a CLI (no `__main__` in that package) | transformers@c809674 tree |
| L18 | Merging gives "+5-10%" | Unsourced | none |
| L319 | `tokenizer: source: union` | Correct | `mergekit/tokenizer/config.py:38` |

## 10-optimization/gptq (quality C)

| Location | Skill says | Correction | Source |
|---|---|---|---|
| L39-55, L79, L151, L203-207 | `auto_gptq` install and API | AutoGPTQ archived 2025-04-11: "unmaintained - we suggest using GPTQModel". transformers' GPTQ quantizer requires `gptqmodel`. | github.com/AutoGPTQ/AutoGPTQ; transformers@c809674 `src/transformers/quantizers/quantizer_gptq.py:42-72` |
| L162-196 | Speed and accuracy tables | Unsourced | none |

## 10-optimization/awq (quality B)

| Location | Skill says | Correction | Source |
|---|---|---|---|
| L142-144, L158-160, L294 | `AwqConfig(version="marlin" / "exllama")` | `version` is a legacy alias for `format` (gemm, gemv, gemv_fast, llm-awq). Kernel selection is `backend=` (AwqBackend: marlin, exllama_v2, exllama_v1, gemm, machete, ...). | transformers@c809674 `src/transformers/utils/quantization_config.py:72-92, 827-831` |
| L297-300 | AutoAWQ deprecated | Correct: archived 2025-05-11, adopted by vLLM llm-compressor; last tested Torch 2.6.0 / Transformers 4.51.3 | github.com/casper-hansen/AutoAWQ |
| L106 | Accuracy table | Unsourced | none |

## 10-optimization/hqq (quality B)

| Location | Skill says | Correction | Source |
|---|---|---|---|
| L44-48 | `pip install hqq[torch\|torchao\|bitblas\|marlin]` | No extras are defined | hqq@a658cda `setup.py`, `pyproject.toml` |
| L156-169 | `HQQLinear.set_backend("torchao_int4" / "marlin")` | `HQQBackend` has only PYTORCH, PYTORCH_COMPILE, ATEN. Fused kernels: `hqq.utils.patching.prepare_for_inference(model, backend="gemlite" \| "torchao_int4")`. ATEN supports axis=0 only. | `hqq/core/quantize.py:274-283`; `Readme.md:128-150, 135-137` |
| L61, L107 | "axis=1 quantizes along output dim" | `axis` is the grouping axis; axis=0 gives better quality, some fast paths need axis=1 | `Readme.md:31` |

## 10-optimization/bitsandbytes (quality B)

| Location | Skill says | Correction | Source |
|---|---|---|---|
| L86 | "24 GB: 70B in 4-bit" | INFERRED: by the skill's own L71 formula, 70e9 × 0.5 B = 35 GB of weights alone. QLoRA: 65B fine-tuning on a single 48 GB GPU. | 2305.14314 abstract |
| L15 | "<1% quality loss" | Unsourced | none |

## 10-optimization/flash-attention (quality B)

| Location | Skill says | Correction | Source |
|---|---|---|---|
| L83, L100 | `torch.backends.cuda.sdp_kernel(...)` | Deprecated (FutureWarning); use `torch.nn.attention.sdpa_kernel()` | torch 2.15.0 `torch/backends/cuda/__init__.py:677-685` |
| L249-250 | `pip install flash-attn` includes FP8 | FA3 (beta; H100/H800; CUDA ≥ 12.3; FP8 forward) is built with `cd hopper && python setup.py install` and imported via `flash_attn_3`. FA2 supports Ampere/Ada/Hopper, not Turing. | flash-attention README |

## 10-optimization/gguf (quality C) and 12-inference-serving/llama-cpp (quality C)

| Location | Skill says | Correction | Source |
|---|---|---|---|
| gguf L47-53, L301, L318, L331; llama-cpp L45-54, L141, L153, L166; gguf `references/advanced-usage.md:487-495`, `troubleshooting.md:27, 363-364`; llama-cpp `references/optimization.md:21`, `server.md:59` | `make`, `LLAMA_CUDA=1 make`, `LLAMA_METAL=1` | The Makefile errors out ("replaced by CMake"). Use `cmake -B build && cmake --build build --config Release`; CUDA `-DGGML_CUDA=ON`; Metal on by default on macOS; HIP has its own section. `LLAMA_CUDA` / `LLAMA_METAL` are deprecated aliases. | llama.cpp@e24105d `Makefile:1-10`; `docs/build.md:39-40, 160-161, 198, 393`; `CMakeLists.txt:189-190` |
| gguf L102-112; llama-cpp L110-117 | bpw: Q8_0 8.0, Q6_K 6.0, Q4_K_S 4.0, ... | Per-block bpw: Q2_K 2.625, Q3_K 3.4375, Q4_K 4.5, Q5_K 5.5, Q6_K 6.5625, Q8_0 8.5, IQ4_XS 4.25. Presets (_S/_M/_L) mix tensor types. Q4_K_M: "4.58G, +0.1754 ppl @ Llama-3-8B"; Q8_0 7.96G. | `tools/quantize/quantize.cpp:66, 71, 572-590`; `ggml/src/ggml-common.h:89-90, 259, 321, 333, 350, 368, 380` |
| gguf L397 | `--mmap` | No such flag. `-lm/--load-mode auto\|none\|mmap\|mlock\|mmap+mlock\|dio` (default auto = mmap) | `common/arg.cpp:2677-2694` |
| gguf `references/advanced-usage.md:8-14` | `--draft`, `--draft-n` | Removed; use `--spec-draft-n-max`; `-md` aliases `--spec-draft-model` | `common/arg.cpp:4242, 4368, 4514-4517` |
| llama-cpp L199 | default context 512 | `n_ctx` default 0 = take from model | `common/common.h:484`; `common/arg.cpp:1630-1631` |
| (missing, both) | No MoE offload | `-ot/--override-tensor`, `-cmoe/--cpu-moe`, `-ncmoe/--n-cpu-moe N` | `common/arg.cpp:2741, 2747, 2754` |
| both | TheBloke repos; perf tables | Unsourced or stale (UNVERIFIED that repos are still current) | none |
| llama-cpp | `-i/--interactive` | Still exists (correct) | `common/arg.cpp:1914` |

## 12-inference-serving/vllm (quality B)

| Location | Skill says | Correction | Source |
|---|---|---|---|
| L335 | `--speculative-model` | Removed; `--speculative-config` JSON | vllm@2bb0055 `vllm/engine/arg_utils.py:1950-1961` |
| L85-86 | `vllm serve --enable-metrics --metrics-port` | Those flags exist only for `run_batch`. The server exposes `/metrics` on its main port. | `vllm/entrypoints/launchers/run_batch.py:297-321`; `vllm/entrypoints/serve/instrumentator/metrics.py:66-78` |
| L116 | `vllm:gpu_cache_usage_perc` | Now `vllm:kv_cache_usage_perc` | `vllm/v1/metrics/loggers.py:634` |
| intro | "24x throughput" | Unsourced | none |

## 12-inference-serving/sglang (quality B)

| Location | Skill says | Correction | Source |
|---|---|---|---|
| L343-344 | `--speculative-model` | Fields: `speculative_algorithm`, `speculative_draft_model_path`, `speculative_num_steps`, `speculative_eagle_topk`, `speculative_num_draft_tokens` | sglang@e7ff651 `python/sglang/srt/arg_groups/fields/spec.py:32, 37, 59`; `field_order.py:258-276` |
| L63 | `--enable-radix-cache` | Radix cache is on by default; the flag is `disable_radix_cache` | `fields/memory.py:75` |
| tables | Perf numbers | Unsourced | none |
| install | flashinfer cu121 / torch2.4 index | UNVERIFIED, probably stale | none |

## 12-inference-serving/tensorrt-llm (quality B)

| Location | Skill says | Correction | Source |
|---|---|---|---|
| L68 | `output.text` | `output.outputs[0].text` | TRT-LLM quick-start guide |
| L119-122 | `LLM(..., dtype="fp8")` | FP8 comes from pre-quantized ModelOpt checkpoints / quantization config | same |
| L76 | `--tp_size 4 \   # comment` | INFERRED: text after `\` (the comment) ends the line continuation in bash | bash semantics |
| intro | "24,000 tok/s", "100×" | Unsourced | none |

## 03-fine-tuning/peft (quality B)

| Location | Skill says | Correction | Source |
|---|---|---|---|
| L24, L147 | QLoRA: 70B on a single 24 GB GPU | INFERRED: NF4 weights ≈ 70e9 × 0.5 B = 35 GB > 24 GB. QLoRA reports 65B on one 48 GB GPU. | 2305.14314 abstract |
| L297 | `SFTConfig(max_seq_length=...)` | `max_length`; `max_seq_length` no longer exists in TRL | trl@b292ec4 `trl/trainer/sft_config.py:206` |
| L74 | 13,631,488 trainable params | Correct. INFERRED: per layer 16×8192 + 2×16×5120 + 16×8192 = 425,984; × 32 = 13,631,488 | arithmetic |

## 06-post-training/trl-fine-tuning (quality C)

| Location | Skill says | Correction | Source |
|---|---|---|---|
| L94; `references/sft-training.md:75, 89` | `SFTTrainer(tokenizer=...)` | `processing_class=` | trl@b292ec4 `trl/trainer/sft_trainer.py:681` |
| L412; `references/reward-modeling.md:86-92` | `PPOTrainer`, `PPOConfig` | Removed (no class at the pin) | trl@b292ec4 tree |
| `references/dpo-variants.md:73, 91, 140, 207` | `DPOConfig(max_prompt_length=...)` | Not a field; only `max_length` | `trl/trainer/dpo_config.py:200` |
| various | `from trl import GKDTrainer / ORPOTrainer / CPOTrainer / OnlineDPOTrainer / KTOTrainer` | Now under `trl.experimental.<name>` | `trl/experimental/` listing |
| DPO beta | default 0.1 | Correct | `dpo_config.py:113` |

## 06-post-training/grpo-rl-training (quality B)

| Location | Skill says | Correction | Source |
|---|---|---|---|
| L41 | "No separate reward model needed" | GRPO drops the critic/value model: it "foregoes the critic model, instead estimating the baseline from group scores". | 2402.03300v3 §1 (Contributions) |
| L348-352 | Loss "measures KL divergence" | TRL default `beta = 0.0`: no reference model is loaded and no KL term is computed | trl@b292ec4 `trl/trainer/grpo_config.py:706-709` |
| L219, L246 | `GRPOConfig(max_prompt_length=...)` | INFERRED absent from the field list; `max_completion_length` exists | `grpo_config.py:510` |
| L324 | Unsloth `max_seq_length` | UNVERIFIED | none |
| upstream `examples/reward_functions_library.py` | Code reward via `exec()` | Host execution of model output; not vendored (Markdown-only), README pointer excluded | skill tree |

## 08-distributed-training/megatron-core (quality C)

| Location | Skill says | Correction | Source |
|---|---|---|---|
| `references/training-recipes.md:447-485`; `parallelism-guide.md:252-259` | V3 recipe: `num-query-groups 16` | V3 uses MLA (no GQA groups) | 2412.19437 §2.1.1 |
| same | `shared-expert-intermediate-size 18432` | Expert (routed and shared) intermediate size 2048; 18432 is the dense-layer FFN size | 2412.19437 §4.2 |
| same | "topk: 8 # Multi-head latent attention" | Comment mislabels top-8 routing as MLA | 2412.19437 §2.1 |
| same | lr 2.7e-4, gbs 4096 | LR 2.2e-4 constant, then cosine to 2.2e-5; batch ramps 3072 → 15360 over the first 469B tokens | 2412.19437 §4.2 |
| same | TP=2, bf16 | No TP ("without using costly tensor parallelism"): PP16, EP64 across 8 nodes, ZeRO-1 DP. FP8 mixed-precision training. | 2412.19437 §1, §3.2, §3.3 |
| same | "DP 0.5", "total 4096 uses 1024" | Arithmetic is meaningless | — |
| SKILL.md:216 | `--fp8-hybrid` | `--fp8-format hybrid` (`fp8: Literal['e4m3','hybrid']`, arg name `--fp8-format`) | Megatron-LM@50843e0 `megatron/core/transformer/transformer_config.py:776-781` |
| L153 | `TOTAL_GPUS = TP*PP*EP*DP` | UNVERIFIED | none |

## 04-mechanistic-interpretability/saelens (quality B)

| Location | Skill says | Correction | Source |
|---|---|---|---|
| L77, L204 | `sae, cfg_dict, sparsity = SAE.from_pretrained(...)` | v6 returns only the SAE; tuple unpacking deprecated; use `SAE.load_from_pretrained_with_cfg_and_sparsity()` | SAELens v6 migration guide |
| training section | `SAETrainingRunner` with flat config | Renamed `LanguageModelSAETrainingRunner`; nested config (sae / logger sections, e.g. `StandardTrainingSAEConfig`) | same |
| L62 | "70% interpretable" | UNVERIFIED | none |

## 11-evaluation/lm-evaluation-harness (quality B)

| Location | Skill says | Correction | Source |
|---|---|---|---|
| L104, L172 | `--num_fewshot 5 \  # comment` | INFERRED: the comment after `\` breaks continuation | bash semantics |
| L198, L215 | `os.system(f"lm_eval ... {checkpoint_path}")` | INFERRED: shell-injection-prone; use `subprocess.run([...], check=True)` | Python docs semantics |
| results | `"acc,none"` keys | UNVERIFIED (docs fetch inconclusive) | none |
| `references/api-evaluation.md` | OpenAI / Anthropic paid APIs | Excluded (policy) | repo policy |

## 05-data-processing/nemo-curator (quality B)

| Location | Skill says | Correction | Source |
|---|---|---|---|
| install, API | `nemo-curator[text_cuda12]`, `[cpu]`; `DocumentDataset` | README describes a Ray-based stage/pipeline design since 26.02 (latest 26.04), extras such as `text_cpu`, `text_cuda13`. Skill API suspected stale (not line-verified). | NVIDIA-NeMo/Curator README |

## Suspected errors in widely used references (summary)

- Forward and reverse KL are swapped in the distillation skill. This mistake is common in tutorials. The definition to trust is MiniLLM Eq. 1.
- Wanda is often re-implemented with a global threshold and mean |X|. The paper and the code use the per-output-row |W| · ‖X‖₂.
- Speculative-sampling pseudocode often omits the residual resample and the bonus token.
- The "2:4 = 2× speedup" claim does not match the measured 1.24-1.63× (Wanda Table 5).
- DeepSeek-V3 router and recipe misdescriptions: sigmoid gating with a selection-only bias, 2048-wide experts, and no TP.
