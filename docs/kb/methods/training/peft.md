# Parameter-efficient fine-tuning (LoRA, QLoRA, DoRA) and MoE experts: method reference

**Scope.** LoRA, QLoRA (NF4, double quantization, paged optimizers) and DoRA: exact
parameterisations, initialisation and hyperparameters. How the `peft` library applies LoRA to
fused MoE expert tensors and routers. Public, verified facts only.

**Sources verified on 2026-12-16.**

| Key | Source | Pin |
|---|---|---|
| LoRA | Hu et al., "LoRA: Low-Rank Adaptation of Large Language Models" | arXiv:2106.09685 |
| QLoRA | Dettmers et al., "QLoRA: Efficient Finetuning of Quantized LLMs" | arXiv:2305.14314 |
| DoRA | Liu et al., "DoRA: Weight-Decomposed Low-Rank Adaptation" | arXiv:2402.09353 |
| peft | github.com/huggingface/peft (`__version__ = "1.0.0.dev0"`) | `bf1ff3a1460d82c3cee9d8999425a19e3a97e620` |
| DoRA-code | github.com/NVlabs/DoRA (official) | `7e2f10abbe8efe212c8fca1d983ae1d04ef13a18` |

---

## 1. LoRA (Hu et al.)

- Parameterisation (LoRA §4.1): `W_0 ∈ R^{d×k}`, update `ΔW = BA` with `B ∈ R^{d×r}`,
  `A ∈ R^{r×k}`, `r ≪ min(d,k)`. Forward pass, LoRA Eq. 3: `h = W_0 x + ΔW x = W_0 x + BAx`.
  Since `h = W_0 x`, d is the output dim and k the input dim.
- Init (LoRA §4.1): "random Gaussian initialization for A and zero for B", so ΔW = 0 at step 0.
- Scaling (LoRA §4.1): ΔWx is scaled by **α/r**. "We simply set α to the first r we try and do
  not tune it". With Adam, tuning α ≈ tuning the learning rate.
- No inference latency: BA can be merged into W_0 (LoRA §4.1 "No Additional Inference Latency").
- Scope of the original study: **only attention weights** were adapted and the MLP was frozen.
  "We leave the empirical investigation of adapting the MLP layers ... to a future work"
  (LoRA §4.2). On GPT-3, adapting {W_q, W_v} was best at a fixed parameter budget, and r = 1
  already sufficed for {W_q, W_v} on WikiSQL/MNLI (LoRA §7.1-7.2).
- Memory claims (LoRA §4.2): up to 2/3 VRAM reduction. GPT-3 175B training VRAM went from 1.2 TB
  to 350 GB. With r = 4 on q,v only, the checkpoint shrinks from 350 GB to 35 MB.

### peft implementation (pin `bf1ff3a`)
- Scaling `lora_alpha / r`, or `lora_alpha / sqrt(r)` with `use_rslora`
  (`src/peft/tuners/lora/layer.py:282-285`).
- Init: **the default is Kaiming-uniform for A** (`a=√5`, "the same way as the default for
  nn.Linear", referencing microsoft/LoRA `loralib/layers.py#L124`), with B = 0. Gaussian A
  (`std = 1/r`) only when `init_lora_weights="gaussian"` (`layer.py:365-375`).

**Misstatement to avoid.** "LoRA initializes A from a Gaussian" is true of the paper text
(LoRA §4.1), but **not** of the peft default, which follows the reference `loralib` (Kaiming
uniform). DoRA §3.1 also describes A as Kaiming-uniform.

**Misstatement to avoid.** "LoRA showed attention-only adapters are enough." The LoRA paper never
tested MLP adapters (§4.2). QLoRA later found that LoRA on **all linear transformer-block layers**
is required to match full fine-tuning (QLoRA §4).

---

## 2. QLoRA (Dettmers et al.)

Single-layer formulation, QLoRA Eq. 5-6:

```
Y^BF16 = X^BF16 · doubleDequant(c1^FP32, c2^k-bit, W^NF4) + X^BF16 · L1^BF16 · L2^BF16
doubleDequant(c1, c2, W) = dequant(dequant(c1, c2), W^4bit) = W^BF16
```

- **Storage vs compute dtypes** (QLoRA §3): one low-precision storage type (usually 4-bit) and a
  BF16 compute type. Weights are dequantized to BF16 and the matmul runs in 16-bit. Gradients
  flow only to the adapters. ∂X/∂W is computed in BF16 via the dequantized weight (QLoRA §3).
- **NF4** (QLoRA §3 "4-bit NormalFloat"): quantile quantization for N(0,1)-distributed weights,
  normalised to [−1, 1] with absmax scaling per block. Quantile estimate, QLoRA Eq. 4:
  `q_i = ½(Q_X(i/(2^k+1)) + Q_X((i+1)/(2^k+1)))`. The data type is made asymmetric to get an exact
  zero: 2^{k−1} quantiles for the negative side and 2^{k−1}+1 for the positive side, merged with
  one duplicate zero removed. The exact 16 NF4 values are listed in QLoRA App. E.
- **Double quantization** (QLoRA §3): first-level blocksize 64 for W with FP32 constants
  (32/64 = 0.5 bit/param). The constants c2 are themselves quantized to FP8 with blocksize 256,
  after mean-centering. Overhead: `8/64 + 32/(64·256) = 0.127` bit/param, a saving of
  **0.373 bit/param** (≈3 GB for a 65B model, QLoRA §1).
- **Paged optimizers** (QLoRA §3): optimizer states use NVIDIA unified memory and are evicted to
  CPU RAM on GPU OOM. They are needed for 33B/65B on 24/48 GB GPUs, and at batch 16 on a 65B model
  they ran at the same speed as regular optimizers (QLoRA §4).
- **Adapter placement** (QLoRA §4): "LoRA on all linear transformer block layers are required to
  match full finetuning performance". r "do[es] not affect performance" in that setting
  (QLoRA §4, App. A.1).
- Guanaco hyperparameters (QLoRA App. B.2): NF4 + DQ, BF16 compute, **r = 64, α = 16, all linear
  layers**, Adam β2 = 0.999, max grad norm 0.3, LoRA dropout 0.1 (≤13B) / 0.05 (33B, 65B),
  constant LR, group-by-length. For 33B/65B, LR halved and batch doubled (QLoRA §5.1).
- Result claim (QLoRA Fig. "Mean 5-shot MMLU" caption): NF4 + DQ matches BF16. FP4 is about one
  point behind.

**Misstatement to avoid.** "QLoRA trains in 4-bit." Only frozen base weights are **stored** in
NF4. Compute is BF16 and the trainable LoRA weights are BF16 (QLoRA Eq. 5, §3).

**Note.** QLoRA calls NF4 "information-theoretically optimal" for zero-mean normal data
(QLoRA §3). That optimality is with respect to equal-mass bins under the normality assumption
(App. F argues normality). It is not a claim of minimum MSE.

---

## 3. DoRA (Liu et al.)

- Weight decomposition, DoRA Eq. 2: `W = m · V/‖V‖_c`, with magnitude `m ∈ R^{1×k}`, direction
  `V ∈ R^{d×k}`, and `‖·‖_c` "the vector-wise norm of a matrix across each column" (DoRA §3.2).
- DoRA, Eq. 5: `W' = m · (W_0 + BA) / ‖W_0 + BA‖_c`. Init `m = ‖W_0‖_c`, `V = W_0` (frozen). m is
  trainable and the direction is updated by LoRA (DoRA §4.1). DoRA is mergeable, so there is no
  inference latency.
- Gradients, Eq. 6-7. The **training-overhead reduction** (§4.3) treats `‖V + ΔV‖_c` as a constant
  (detached), so `∇_{V'}L = (m/C) ∇_{W'}L` (Eq. 11). Reported effect: about 24.4% (LLaMA) and 12.4%
  (VL-BART) training-memory reduction, with an accuracy difference of 0.2 on LLaMA.
- Analysis claim (DoRA §3.2, §4.1): the correlation between direction change ΔD and magnitude
  change ΔM is −0.62 for FT, −0.31 for DoRA and +0.83 for LoRA (VL-BART query weights).
- Headline commonsense gains vs LoRA: +3.7/+1.0 (LLaMA-7B/13B), +2.9 (LLaMA2-7B), +4.4
  (LLaMA3-8B) (DoRA §1).

**Notation vs code (INFERRED from shapes).** In the paper's convention (inherited from LoRA,
`h = W_0 x`, `W_0 ∈ R^{d×k}`), a per-column norm with `m ∈ R^{1×k}` is one magnitude per **input**
feature. Both the official code (`commonsense_reasoning/peft/src/peft/tuners/dora.py:243`,
`torch.linalg.norm(weight, dim=1)` on an `nn.Linear` weight of shape (out, in)) and peft
(`src/peft/tuners/lora/dora.py:86-90`, `torch.linalg.norm(weight, dim=1)`, commented
"column-wise") compute one magnitude per **output** row. Follow the code when reproducing
results.

---

## 4. PEFT on MoE experts and routers (peft @ `bf1ff3a`)

**Experts as fused 3-D parameters.** Many Transformers MoE implementations store experts as a
stacked `nn.Parameter` (e.g. `experts.gate_up_proj`, `experts.down_proj`) rather than per-expert
`nn.Linear`. These can only be adapted with **`target_parameters`**, not `target_modules`
(`src/peft/tuners/lora/config.py:685-696`; docs
`docs/source/package_reference/lora.md:411-413`).

`ParamWrapper` (`src/peft/tuners/lora/layer.py:2573` onward):
- **Shape handling.** For a 3-D parameter, shape is read as `(num_experts, in, out)`
  (`layer.py:2635-2638`). If the base layer is not `is_transposed`, in/out are swapped for the
  `(experts, out, in)` layout (`layer.py:2673-2678`). Docs caveat: dim 0 is assumed to be the
  expert dimension (`lora.md:419-420`).
- **One rank-r adapter per expert.** `lora_A = Linear(in, r·num_experts)`,
  `lora_B = Linear(r·num_experts, out)` (`layer.py:2691-2694`). The trainable parameter count
  therefore scales with the number of experts.
- **Restrictions.** No DoRA or other LoRA variants (`layer.py:2669-2671`) and no
  `lora_dropout ≠ 0` (`layer.py:2682-2686`).
- **How the delta is applied.** Through `nn.utils.parametrize`. Accessing `module.weight` directly
  does **not** apply LoRA (`layer.py:2577-2579`). A single-adapter path folds
  `W + scaling·lhs@rhs` into one `baddbmm` to avoid a second full-stack temporary
  (`layer.py:2543-2561`).
- **Inference overhead** (docs `lora.md:415`): PEFT "always materializes the LoRA contribution
  for each expert even if only a small amount of experts is required". This causes a substantial
  slowdown at decode time. The recommendation is `merge_adapter()` / `merge_and_unload()`.
- **Rank budget recipe** (docs `lora.md:424-451`): `effective_r = max(1, r // num_experts)` for
  expert parameters via `rank_pattern`, "to keep the total LoRA parameter budget similar to dense
  layers" (attributed in the docs to the Thinking Machines "LoRA Without Regret" blog). The docs
  also say vLLM supports fused-MoE LoRA "since v0.11.2" (not verified against vLLM here).

**Routers.**
- In Transformers v5 the experts are fused parameters and "the router became a custom module".
  peft's v4→v5 conversion maps the v4 router name `gate` to `gate.weight` for Mixtral and
  Qwen2-MoE (`src/peft/utils/transformers_weight_conversion.py:332-346, 356-374`).
- `"all-linear"` on a v4 model matched every `nn.Linear`, **including the router** `gate`. The
  v5 resolver re-adds the v4 expert and router names so that behaviour is preserved
  (`transformers_weight_conversion.py:362-374`).
- INFERRED: whether to adapt the router is a design choice that no source read here evaluates.
  Adapting it changes expert selection, and therefore which experts' adapters are trained.
  Excluding it keeps routing identical to the base model at initialisation, since B = 0 gives
  ΔW = 0. Choose `target_modules` explicitly rather than `"all-linear"` when router behaviour
  matters.

**Quantized base + experts.** QLoRA's recipe dequantizes per use (QLoRA Eq. 5). peft's DoRA path
dequantizes `Linear4bit` weights to compute norms (`dora.py:107-111`). Whether
`target_parameters` works on bitsandbytes-quantized 3-D expert tensors was not verified at this
pin. Treat it as UNVERIFIED.

---

## 5. Applicability to MoE coding models (INFERRED)

- INFERRED. Memory for per-expert LoRA on one projection: `num_experts · r · (in + out)`
  parameters (from `layer.py:2693-2694`). Example: 64 experts, r = 8, in = out = 1536 gives
  64·8·3072 ≈ 1.57 M parameters per projection per layer. The `r // num_experts` recipe brings
  this back to dense-layer scale.
- INFERRED. For residency/offload deployment the merged weights must be re-quantized after
  merging, so a QLoRA adapter is not "free" at deploy time unless the serving stack applies LoRA
  unmerged.
- INFERRED. After expert pruning, adapter rank for the surviving experts is a free parameter.
  QLoRA's finding that r matters little when all layers are adapted (QLoRA §4) was measured on
  dense LLaMA and is not established for MoE experts.
