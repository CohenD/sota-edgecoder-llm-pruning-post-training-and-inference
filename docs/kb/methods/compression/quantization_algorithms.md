# Quantization algorithms (how values are chosen)

**Scope:** post-training weight quantization (GPTQ, AWQ, HQQ), weight-activation smoothing
(SmoothQuant), vector/codebook quantization (QuIP#, AQLM), and quantization-aware training
basics (Jacob et al., LLM-QAT).

The *storage formats* these algorithms target (MX, NVFP4, FP8, GGUF) are in
`quantization_formats.md`.

**Sources verified on 2026-12-16.**

| Key | Source | Pin |
|---|---|---|
| GPTQ | Frantar et al., arXiv 2210.17323 | code `IST-DASLab/gptq` @ `2d65066eeb06a5c9ff5184d8cebdf33662c67faf` |
| AWQ | Lin et al., arXiv 2306.00978 (paper text: MLSys, Best Paper Award) | code `mit-han-lab/llm-awq` @ `d6e797a42b9ef7778de8ee2352116e0f48a78d61` |
| HQQ | Badri & Shaji, blog https://dropbox.github.io/hqq_blog/ (Mobius Labs, Nov 2023) | code `dropbox/hqq` @ `a658cda516b2f755d7afef848b58651202eb2a48` |
| SmoothQuant | Xiao et al., arXiv 2211.10438 | code `mit-han-lab/smoothquant` @ `c61476d728e42ae0d8a35e7e78494edcac3237b5` |
| QuIP# | Tseng et al., arXiv 2402.04396 | code `Cornell-RelaxML/quip-sharp` @ `1d8f873e9a2a8b86b12bb1064c312c5689b77d98` (cloned, not inspected) |
| AQLM | Egiazarian et al., arXiv 2401.06118 | code `Vahe1994/AQLM` @ `e79a896ed6656fe4ed06193d42d004e7d0bbdbb2` |
| LLM-QAT | Liu et al., arXiv 2305.17888 | — |
| IntQAT | Jacob et al., arXiv 1712.05877 | — |

Venues other than AWQ's were not verified. The arXiv metadata API was rate-limited during this
task.

---

## 1. GPTQ (arXiv 2210.17323)

### Objective and algorithm
- **Layer-wise objective** (§3, Eq. 1): `argmin_Ŵ ‖WX − ŴX‖²₂`, solved row by row.
- **OBQ background** (§3, Eqs. 2–3). Quantize one weight `w_q` at a time and update the rest by
  `δ_F = −(w_q − quant(w_q))/[H_F⁻¹]_qq · (H_F⁻¹)_{:,q}`, with `H_F = 2X_F X_Fᵀ`.
- **GPTQ changes** (§4):
  - **Step 1, "Arbitrary Order Insight".** All rows share one fixed column order, so `H⁻¹` is
    shared across rows.
  - **Step 2, "Lazy Batch-Updates".** Process `B = 128` columns at a time and apply the
    accumulated update to the rest of the matrix once per block (Eqs. 4–5).
  - **Step 3, "Cholesky Reformulation".** Precompute the needed rows of `H⁻¹` via a Cholesky
    decomposition, with dampening of 1% of the mean diagonal added to `H`.
- **Algorithm 1** (§4). `H⁻¹ ← Cholesky(H⁻¹)ᵀ` with `H⁻¹ = (2XXᵀ + λI)⁻¹`. Blocked loop over
  columns with error `E`.

### Paper defaults and numbers
- **Calibration:** 128 random 2048-token segments from C4 (§5).
- **Grouping overhead** (§5). Group size 1024 costs about 0.02 extra bits; group size 128 about
  0.15 extra bits.
- **Extreme settings** (§5).
  - About 2.2 bits with grouping is within 1.5 PPL points.
  - About 2.6 bits (group size 32) is within 0.6–0.7.
  - Ternary with group size 8 on OPT-175B gives 9.20 WikiText-2 PPL.
- **MoE.** No MoE experiments in the paper.

### Reference implementation (`gptq.py`)
- **Hessian accumulation:** `add_batch` L32-L58. `inp *= sqrt(2/nsamples)`, then
  `H += inp·inpᵀ` (L56-L58).
- **Signature:** `fasterquant(blocksize=128, percdamp=.01, groupsize=-1, actorder=False,
  static_groups=False)` (L60-L61).
- **Repository options:**
  - `static_groups` precomputes all group grids (L81-L86);
  - `actorder` permutes columns by descending `diag(H)` (L89).
- **Damp and inverse:** damp `percdamp·mean(diag H)` (L98). `cholesky → cholesky_inverse →
  cholesky(upper)` (L101-L103).
- **Updates:** intra-block L137-L138; inter-block `W[:, i2:] -= Err1 · Hinv[i1:i2, i2:]`
  (L143).
- **Group parameters** are refreshed every `groupsize` columns unless static (L120-L128).

### Common misstatements
- **"Act-order is part of the GPTQ paper."** It is a later repository addition.
  - The README introduces `--act-order` and `--true-sequential` as "new tricks"
    (`README.md:L23`) and `--static-groups` separately (`README.md:L17`).
  - Reported gains (`README.md:L23`, `L40`): LLaMA-7B 7.15 → 6.09 Wiki2 PPL; OPT-66B 9.55 → 9.34
    (4-bit) and 14.16 → 9.95 (3-bit).
- **"act-order + groups is free."** Without `static_groups`, act-order with groups produces
  groups in permuted order, i.e. inference changes (`README.md:L17`).
- **"GPTQ = 4.0 bpw."** Group size 128 adds about 0.15 bits (§5); see the formats file for exact
  per-format arithmetic.

---

## 2. AWQ (arXiv 2306.00978)

### Method (§3)
- **Observation.** 0.1–1% of weight channels are salient. Keeping them in FP16 by *activation*
  magnitude, not weight magnitude, recovers most of the error (§3.1, Table 1).
- **Scaling instead of mixed precision** (§3.2).
  - Quantizing `w·s` and dividing the input by `s` changes the error ratio to `(Δ'/Δ)·(1/s)`
    (Eqs. 2–3).
  - Objective `s* = argmin_s ‖Q(W·diag(s))(diag(s)⁻¹·X) − WX‖` (Eq. 4).
- **Search space** (Eq. 5). `s = s_X^α`, `α* = argmin_α L(s_X^α)`, where `s_X` is the per-channel
  mean activation magnitude. `α` is grid-searched over [0, 1] (grid size 20, §3.2/§4).
  Weight clipping is also searched.
- **Calibration.** A small Pile subset "in order not to overfit to a specific downstream domain"
  (§4). The paper reports a 10× smaller calibration set than GPTQ (16 vs 192 sequences).

### Reference implementation
- **Activation statistic:** `awq/quantize/auto_scale.py:L29-L30` (`x.abs().view(-1, C).mean(0)`).
- **Scale search:** `_search_module_scale`, `auto_scale.py:L109-L153`.
  - `n_grid = 20` (L124).
  - `scales = x_max.pow(ratio).clamp(min=1e-4)`, then divided by `sqrt(max·min)` (L128-L131).
- **Clip search:** `awq/quantize/auto_clip.py:L11-L42`. `n_grid=20`, `max_shrink=0.5`,
  `n_sample_token=512`. The max value shrinks by `(1 − i/n_grid)`.
- **Quantizer:** `awq/quantize/quantizer.py:L61-L94`.
  - With `zero_point` (default): asymmetric, `scales = (max − min)/(2^n − 1)` (L69-L75).
  - Real-quant packing asserts "We only support zero_point quantization now" (L130).
- **Calibration:** `awq/utils/calib_data.py:L5` (`pileval`, `n_samples=512`, `block_size=512`);
  `awq/quantize/pre_quant.py:L107-L124`.
- **CLI:** `awq/entry.py:L51-L53`. `--q_group_size` default −1; `--no_zero_point` off. The paper
  uses group size 128 throughout (§4).

### MoE result (paper)
Mixtral-8x7B WikiText-2 PPL (Table 5): FP16 5.94, INT4-g128 6.05, INT3-g128 6.52.

### Common misstatements
- **"AWQ uses symmetric absmax quantization."** The analysis in §3 uses an absmax quantizer
  (Eq. 1). The released kernels and pseudo-quantizer use asymmetric with zero point by default
  (`quantizer.py:L69-L75`, L130).
- **"AWQ is calibration-free."** It needs activation statistics for `s_X` (Eq. 5). It is just
  less sensitive to the calibration distribution than GPTQ (§4, PubMed/Enron study).

---

## 3. HQQ: Half-Quadratic Quantization (blog plus `dropbox/hqq`)

### Method (blog)
- **Objective:** `argmin_{z,s} φ(W − Q⁻¹_{z,s}(Q_{z,s}(W)))` with a sparsity-promoting
  `φ = ‖·‖_p`, `p < 1`.
- **Half-quadratic splitting.** Introduce `W_e` and alternate:
  - **sp1, shrinkage:** `W_e ← shrink_{l_p}(W − Q⁻¹(Q(W)), β)`;
  - **sp2, zero-point:** `z ← mean(W_q − (W − W_e)/s)`;
  - then `β ← κβ`.
- **What is optimised.** Only the zero-point `z`; the scale is fixed. No calibration data
  (weights only).
- **Blog benchmark settings:** `p = 0.7`, `β = 1`, `κ = 1.01`, 20 iterations.

### Reference implementation
- **Shrinkage operator:** `hqq/core/optimize.py:L96-L106` (`shrink_lp_op`):
  `sign(x)·relu(|x| − β⁻¹|x|^{p−1})`.
- **Default optimiser.** `optimize_weights_proximal = optimize_weights_proximal_legacy` (L261),
  defined at L209-L256.
  - Defaults: `lp_norm=0.7`, **`beta=1e1`**, `kappa=1.01`, `iters=20`.
  - It stops when the mean absolute error stops decreasing (L244-L247).
  - The step (L201-L206) does `zero = mean(W_q − (W_f − W_e)·scale)`.
- **Inverted scale.** Scales are stored inverted during optimisation.
  - `scale = max_v/(max − min)`, `zero = −min·scale`, `W_q = round(W·scale + zero)`
    (`hqq/core/quantize.py:L122-L131`).
  - The scale is inverted for storage (L155).
- **`Quantizer.quantize` defaults:** `nbits=4`, `group_size=64`, `round_zero=False`, `axis=0`
  (`quantize.py:L80-L85`).
- **Alternative optimisers.**
  - `optimize_weights_proximal_v2` (L113-L186) adds `tol`, `early_stop` and an optional
    `scale_gridsearch`. The `_slow` partial (L264-L275) runs it for 100 iterations without
    early stop.
  - `optimize_weights_autograd` (L303+) is commented as an "L1 with SGD optimizer: supports
    scale and W_q updates" (L277-L278).

### Common misstatements
- **"HQQ optimises scale and zero."** The blog and the default code update only the zero-point.
  The optional grid search in the v2 optimiser (L160-L161) and the SGD/autograd variant (L277+)
  are not the default path (L261).
- **"HQQ uses β = 1."** That is the blog's benchmark setting. The code default is `β = 10`
  (`optimize.py:L216`, L123).
- The blog's former `mobiusml.github.io/hqq_blog/` URL returned 404 on the verification date.
  The repository README points to the dropbox URL above.

---

## 4. SmoothQuant (arXiv 2211.10438)

- **Quantizer** (§2, Eq. 1): `Δ = max|X|/(2^{N−1} − 1)`, `X̄ = round(X/Δ)`.
- **Smoothing** (§4). `Y = (X·diag(s)⁻¹)·(diag(s)·W) = X̂·Ŵ` (Eq. 3). `diag(s)⁻¹` is folded into
  the preceding LayerNorm or linear.
- **Migration strength** (Eq. 4): `s_j = max(|X_j|)^α / max(|W_j|)^{1−α}`.
  - `α = 0.5` is the general default, and higher for models with stronger outliers (GLM-130B 0.75).
  - Smoothing factors and static step sizes are calibrated once with 512 random sentences
    from the Pile (§5).
- **Efficiency levels** (§5, Table 2):
  - **O1:** per-tensor weights, per-token dynamic activations;
  - **O2:** per-tensor dynamic activations;
  - **O3:** per-tensor static activations.
- **MoE result** (Table 7). Mixtral-8x7B W8A8: 3.893 vs FP16 3.842 Wiki2 PPL, with
  **`α = 0.8`**, per-token activations and per-channel weights.
- **Code.** `smoothquant/smooth.py:L19-L46` (`smooth_ln_fcs`, `alpha=0.5`):
  - weight scales are the max over the fused fcs (L29-L32);
  - `scales = act^α / w^{1−α}` (L34-L35);
  - Llama-style RMSNorm variant at L49-L72.
- **Misstatement.** "α = 0.5 everywhere." Table 7 uses 0.8–0.9 for Llama-2, Mistral and Mixtral.

---

## 5. QuIP# (arXiv 2402.04396)

- **Incoherence processing with the randomised Hadamard transform** (§3). Multiply `W` and `H`
  by RHTs `U·S_U`, `V·S_V`, where `S` are random sign vectors, to bound μ-incoherence
  (Definition in §2.3).
  - The sign vectors add "less than 0.01 bits per weight" for LLM-sized matrices (§3).
- **BlockLDLQ** (§4.1). Adaptive rounding generalised to vector quantization over blocks.
- **E8P codebook** (§4.2).
  - Each 8-weight vector is a 16-bit codeword: 8 bits index into `S`, the 227 elements of
    `|D̂₈|` with norm ≤ √10 plus 29 padding elements; 7 sign bits (the 8th is inferred from
    parity of the sign flips); and 1 bit for a ±¼ shift.
  - That is 16/8 = 2 bpw.
- **Scale cost example** (§2/§4). "A 16 bit scale per group of 64 weights requires an extra
  0.25 bits per weight."
- **Fine-tuning** (§5). Inter-layer fine-tuning during quantization.
- **MoE result** (Table 9, 2-bit without fine-tuning). Mixtral-8x7B Wiki2 3.45 → 4.69 and C4
  6.85 → 8.25.

## 6. AQLM (arXiv 2401.06118)

- **Representation** (§3, Eq. 3).
  - Each group of `g` consecutive input weights is a sum of `M` codewords, one from each
    codebook `C_m ∈ R^{g×2^B}`.
  - Codes cost `M·B` bits per group. Codebooks cost `M·g·2^B·16` bits per layer, plus per-output
    scales.
- **Algorithm** (§3.2–3.4):
  - **Phase 1:** beam search over codes (MRF formulation), initialised by residual K-means;
  - **Phase 2:** codebook update by Adam on the layer objective;
  - **Phase 3:** block-level fine-tuning for intra-layer cohesion.
- **Claim.** It is "the first scheme that is Pareto optimal in terms of accuracy-vs-model-size
  when compressing to less than 3 bits" (§1).
- **MoE result** (Table 3, 2-bit Mixtral-8x7B). AQLM 1.98 bits: Wiki2 4.61, C4 5.75.
  QuIP# 2.01 bits: 4.75 and 5.89. FP16: 3.46 and 5.02.
- **Released checkpoints** (`README.md:L42-L54`). Mixtral-8x7b 1x16: Wiki2 PPL 3.35, 12.6 GB
  (no PV-Tuning). Llama-2-7b 1x16: 5.92, 2.4 GB.
- **Codebook cost (INFERRED arithmetic).**
  - "1x16" with `g = 8` is `M = 1`, `B = 16`: 16 bits per 8 weights = 2 bpw of codes.
  - The codebook is `8·65,536·16 bits = 1 MiB` per layer. For a 4096×4096 layer that is
    `8,388,608 bits / 16,777,216 weights = 0.5` additional bpw.
  - The codebook overhead is amortised only over large matrices. Small per-expert matrices pay
    proportionally more unless codebooks are shared.

---

## 7. QAT basics

### Jacob et al. (arXiv 1712.05877)
- **Affine scheme** (§2.1, Eq. 1): `r = S(q − Z)`, with real-valued scale `S` and integer
  zero-point `Z`.
- **Simulated quantization during training** (§3, Eq. 12):
  `clamp(r; a, b)`, `s(a, b, n) = (b − a)/(n − 1)`,
  `q(r; a, b, n) = ⌊(clamp(r; a, b) − a)/s⌉·s + a`.
- **Ranges** (§3.1). Weights use min/max, activations an EMA of min/max.
- **Integer range.** Weights are int8 in [−127, 127], never −128 (§2.2 / Appendix).
- **BatchNorm folding** (§3.2).

### LLM-QAT (arXiv 2305.17888)
- **Data-free distillation data** (§2.1). The pre-trained model generates its own training
  text: top-1 for the first 3–5 tokens, then sampling.
- **Quantizer** (§2.2, Eq. 3). Symmetric MinMax, `α = max|X|/(2^{N−1} − 1)`. Per-channel weights,
  per-token activations, and per-token KV cache (§2.2.2).
- **Loss** (Eq. 4). Cross-entropy-based logit distillation from the full-precision teacher.

### Common misstatement
- **"QAT papers define the gradient estimator."** The Jacob et al. text read for this note
  specifies the forward simulation (Eq. 12). It does not name the straight-through estimator
  in the sections opened.
  - Treat specific backward rules as UNVERIFIED unless cited from another source.

---

## 8. Applicability to routed-expert MoE checkpoints (INFERRED)

- **Hessian-based methods** (GPTQ, QuIP#, AQLM phase 3) estimate `XXᵀ` per expert from routed
  tokens only. Rarely routed experts get few samples, so dampening dominates their `H`.
  - QuIP# (Table 9) and AQLM (Table 3) report Mixtral results without describing special
    per-expert handling in the sections read.
- **AWQ and SmoothQuant** use per-channel activation statistics. For expert FFNs these come from
  routed tokens only, and the per-expert `s_X` can differ strongly between experts.
- **Weight-only, data-free HQQ** has no calibration-coverage issue for cold experts.
- **Native low-precision experts.** When experts are released already in a 4-bit format with
  block scales (e.g. DeepSeek-V4.1 experts: FP4 E2M1 values with an E8M0 scale per 32 inputs;
  see `docs/kb/deepseek-v41/`), re-quantising them to another 4-bit format is a lossy
  format-to-format conversion, not compression of a high-precision weight.
