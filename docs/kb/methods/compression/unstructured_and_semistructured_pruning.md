# Unstructured and semi-structured (N:M) weight pruning

**Scope:** element-level pruning of linear-layer weights in LLMs: magnitude, SparseGPT, Wanda,
RIA, and the N:M (2:4) pattern. For each: objective, algorithm, defaults, reference code, MoE
behaviour reported, and corrections to common secondary-source claims.
Structured pruning is in `structured_pruning_and_depth_width.md`; expert-level pruning is in
`moe_expert_pruning_and_merging.md`.

**Sources verified on 2026-12-16.** Every claim cites one of these. Paper text was read from the
arXiv HTML rendering; "L123" in a paper citation is not used: papers are cited by section,
equation, algorithm or table number. Code is cited as `path:Lx-Ly` at the pinned SHA.

| Key | Source | Pin |
|---|---|---|
| SparseGPT | Frantar & Alistarh, arXiv 2301.00774 | HTML as fetched 2026-12-16 |
| SparseGPT-code | github.com/IST-DASLab/sparsegpt | `147d2159dc4f3e9f73e47b32c04d7b3708f44436` |
| Wanda | Sun, Liu, Bair, Kolter, arXiv 2306.11695 | HTML as fetched 2026-12-16 |
| Wanda-code | github.com/locuslab/wanda | `8e8fc87b4a2f9955baa7e76e64d5fce7fa8724a6` |
| RIA-code | github.com/biomedical-cybernetics/Relative-importance-and-activation-pruning | `7bc55b06924659ea977f7804b773ce3ef0d55c2f` |
| 2:4 | Mishra et al., "Accelerating Sparse Deep Neural Networks", arXiv 2104.08378v1 | HTML |
| NAEE | Lu et al., arXiv 2402.14800 (only for its Wanda-2:4-on-Mixtral comparison) | HTML |

Notation used throughout: a linear layer `W ∈ R^{d_row × d_col}` (rows = outputs), calibration
inputs `X ∈ R^{d_col × N}` (N tokens), Hessian of the layer-wise squared error `H = X Xᵀ`
(SparseGPT scales it by 2, see below).

---

## 1. Magnitude pruning (baseline)

- **Definition used by the LLM papers.** SparseGPT §3.2 names magnitude pruning (Zhu & Gupta
  2017) as the simple mask-selection option it improves on. Wanda uses magnitude pruning as its
  baseline and extends it to N:M "in a similar spirit" (Wanda §4 Experiments, setup).
- **Comparison group matters.** Wanda §3 ("Comparison Group") reports that pruning per output row
  beats per layer for LLMs, and that this holds "not only for our proposed pruning metric
  (Equation 1) but also the standard magnitude metric". It did not observe this for image
  classifiers.
- **Reference implementation.** Wanda-code `lib/prune.py:L105-L125` (`prune_magnitude`).
  - The score is `|W|` (L114).
  - The unstructured threshold is computed over the **whole layer** (flattened sort, L122), i.e.
    layer-wise, not per output.
- **Common misstatement.** "Magnitude pruning is per-row in Wanda's comparisons." In the released
  code the magnitude baseline is layer-wise (L122) while Wanda is per-output (L176). The paper's
  per-output claim for magnitude comes from its ablation, not from the main baseline.
- **Routed-expert applicability (INFERRED).** Element-wise magnitude pruning applies to each
  expert matrix independently, but gives no memory saving unless the runtime has a sparse format
  for it. See §5 for the only hardware-backed pattern covered here.

---

## 2. SparseGPT (arXiv 2301.00774)

### Objective
- **Layer-wise problem.** SparseGPT Eq. (1):
  `argmin_{M_ℓ, Ŵ_ℓ} ‖W_ℓ X_ℓ − (M_ℓ ⊙ Ŵ_ℓ) X_ℓ‖²₂`
  - `M_ℓ` is a binary mask at a target density.
  - The layers are compressed independently and "stitched together".
- **Exact reconstruction for a fixed mask.** Eq. (2) solves row `i` by least squares on the
  unpruned inputs.
  - The masked Hessian differs per row: `(H_{M_i})⁻¹ ≠ (H⁻¹)_{M_i}`, so the cost is
    `O(d_row · d_col³)` (§3.1, "Different Row-Hessian Challenge").
- **OBS update.** Eq. (3): removing weight `m` gives
  - `δ_m = −(w_m / [H⁻¹]_mm) · H⁻¹_{:,m}`
  - error `ε_m = w_m² / [H⁻¹]_mm`
  - It is exact here because the per-row loss is quadratic (§3.1).

### Algorithm (§3.1–3.4, Algorithm 1)
1. **Hessian synchronisation.**
   - Fix a column order and define nested index sets `U_{j+1} = U_j − {j}` (Eq. 4).
   - All rows share the inverse sequence `(H_{U_j})⁻¹`.
   - Each element of the sequence comes from the previous one by one Gaussian-elimination step
     (Eq. 5), `O(d_col²)` each.
   - Weights left of the current column are frozen; only weights to the right are updated
     ("optimal partial updates").
2. **Adaptive mask selection** (§3.2, "iterative blocking").
   - Every `B_s = 128` columns, choose the mask for the next block from the OBS error `ε` of
     Eq. (3), using the current diagonal of the inverse-Hessian sequence.
   - This lets sparsity differ across columns, which matters for outlier features.
3. **Algorithm 1** is the full pseudocode. Inputs are `H⁻¹ = (XXᵀ + λI)⁻¹`, lazy-update blocksize
   `B`, and mask blocksize `B_s`.
   - `H⁻¹ ← Cholesky(H⁻¹)ᵀ`.
   - The mask keeps the `(1−p)%` of weights with the largest `w_c² / [H⁻¹]_cc²`, using the
     Cholesky-factor diagonal **squared**.
   - Then the error `E = W_{:,j}/[H⁻¹]_jj` (masked to the pruned entries) is propagated to the
     block's remaining columns, and to all later columns at the end of each block.
4. **Semi-structured n:m** (§3.3).
   - Set `B_s = m` and, per row, prune the `n` weights with the lowest Eq. (3) error inside each
     `m`-column group.

### Defaults in the paper
- **Calibration:** 128 random 2048-token segments from the first shard of C4 (§4, "Setup").
  - The Appendix A ablation shows gains flatten quickly with more samples, so 128 is kept.
- **Dampening `λ`:** 1% of the mean Hessian diagonal (Appendix A, "Hessian Dampening"). Values
  across powers of ten perform similarly until very high.
- **Blocksize:** `B_s = 128` (Appendix A, "Mask Selection Blocksize").
  - Blocksize 1 and near-full blocksizes (4096, 8192) are clearly worse.
  - 128 also equals the lazy-update batch size.
- **Joint sparsity and quantization:** 50% sparsity jointly with 4-bit weights on OPT-175B with
  negligible perplexity increase (§1 and §3.5 "Joint Sparsification & Quantization").

### Reference implementation (SparseGPT-code)
- **Hessian accumulation:** `sparsegpt.py:L32-L46` (`add_batch`).
  - Inputs are scaled by `sqrt(2/nsamples)`, so `H = (2/N) Σ x xᵀ` (L45-L46).
- **Core loop:** `sparsegpt.py:L48-L131` (`fasterprune`).
  - Dampening: L72.
  - Cholesky, `cholesky_inverse`, then upper Cholesky: L75-L77.
  - Block loop with `blocksize` used for both `B` and `B_s`: L82-L83.
  - Unstructured mask: L92-L98. N:M mask via `topk` over each `prunem` group: L106-L108.
  - Intra-block update: L122. Inter-block update: L128.
- **CLI defaults:** `opt.py:L253-L273`. `nsamples=128`, `percdamp=.01`, `blocksize=128`,
  `prunen=0`.

### Common misstatements
- **"SparseGPT gives every row the same sparsity."** No.
  - The code thresholds the score over the whole `d_row × 128` block (flattened sort at
    `sparsegpt.py:L96-L98`).
  - So each 128-column block hits `p%` overall, while individual rows can differ.
  - This differs from Wanda's per-output comparison group (§3 below).
- **"The SparseGPT criterion is `w²/[H⁻¹]_mm`."** True for Eq. (3).
  - Algorithm 1 and the code instead divide by the **square** of the Cholesky-factor diagonal
    (`sparsegpt.py:L96`).
  - That square equals the current diagonal of the inverse-Hessian sequence, so the two agree.
  - Copying Eq. (3) onto the Cholesky factor without squaring is a bug (INFERRED from Algorithm 1
    and GPTQ (2210.17323) §4 "Step 3: Cholesky Reformulation", which notes the Cholesky row is divided by `([H⁻¹]_qq)^{1/2}`).
- **"Pruning is calibration-free."** It is not: it needs `X Xᵀ` from calibration data (§4).
- **MoE behaviour.** The SparseGPT paper has no MoE experiments: no match for
  "mixture-of-experts", "MoE" or "Mixtral" in its text.

**Routed-expert applicability (INFERRED).**
- Per-expert Hessians need tokens routed to that expert, so rarely routed experts get few
  calibration columns and an ill-conditioned `H`.
- The 1% dampening then dominates. Expect weaker reconstruction for cold experts unless
  calibration is long enough to cover them.

---

## 3. Wanda (arXiv 2306.11695)

### Metric and algorithm
- **Score.** Wanda Eq. (1): `S_ij = |W_ij| · ‖X_j‖₂`.
  - `‖X_j‖₂` is the ℓ2 norm of input feature `j` over all `N×L` calibration tokens.
  - ℓ2 worked better than ℓ1 and ℓ∞ (§3, "Pruning Metric").
- **Comparison group.** Eq. (2): `G_ij = {W_uv | u = i}`, i.e. per output row.
  - `s%` of the weights feeding each output are removed (§3, "Comparison Group").
- **No weight update.** The pruned weights are zeroed and the rest are left unchanged (§3,
  Algorithm 1).
- **N:M extension** (§3, "Structured N:M Sparsity"). Compare with the same metric within every
  `M` consecutive weights of an output row.
- **Relation to SparseGPT** (§3, "Remark", Eqs. 3–4).
  - The SparseGPT metric `|W|²/diag((XᵀX+λI)⁻¹)` reduces to (Wanda score)² when `λ = 0` and only
    the diagonal of `XᵀX` is kept.

### Defaults in the paper
- **Calibration:** 128 sequences from the C4 training set, same as SparseGPT (§4, "Setup").
- **Sparsity types:** unstructured, 4:8 and 2:4 (§4).
- **Speed.** Measured 2:4 speedup is about **1.6×** for linear-layer matmuls on LLaMA-65B,
  batch 1, NVIDIA A6000, with CUTLASS kernels (§4, Table 5).
- **Recovery.**
  - LoRA (r = 8 on q and v, 1 GPU, 12 h) and full fine-tuning on C4 with the mask fixed (§5 Analysis,
    Table 6; Appendix D.5).
  - Example: 2:4 LLaMA-7B zero-shot improves from 48.53 after LoRA.

### Reference implementation (Wanda-code)
- **Activation statistic:** `lib/layerwrapper.py:L16-L35`.
  - `scaler_row` is a running mean of `‖x_j‖²` over samples (L31, L35).
- **Core:** `lib/prune.py:L127-L211` (`prune_wanda`).
  - Metric `|W| · sqrt(scaler_row)`: L166.
  - N:M via `topk(..., largest=False)` per `prune_m` group: L169-L174.
  - Per-row sort (`dim=-1`): L176.
  - Optional `use_variant` bisection on `α` for a cumulative-score threshold: L178-L196,
    helper L97-L103.
- **Defaults:** `main.py:L31-L33`. `seed=0`, `nsamples=128`.

### Common misstatements
- **"Wanda is SparseGPT without the update."** Only approximately.
  - The metric differs as well: it is diagonal-only with `λ = 0` (Eqs. 3–4).
  - The comparison group also differs: per row in Wanda, per `d_row×B_s` block in SparseGPT's
    code.
- **"2:4 gives 2× speedup."** The hardware claim is 2× *math throughput* on Ampere sparse
  Tensor Cores (2104.08378 §3.2).
  - Wanda measures about 1.6× on linear layers only (Table 5), not end to end.
- **"Wanda uses the ℓ2 norm."** The code ranks by `sqrt(mean ‖x_j‖²)` (L166; L35).
  - It differs from `‖X_j‖₂` by a constant factor per layer, so the ranking is identical.
- **MoE behaviour.** The Wanda paper has no MoE experiments (no match for MoE terms).
  - NAEE (2402.14800) compares a Wanda 2:4 Mixtral-8x7B against expert pruning on GSM8K (§4,
    task-specific results).
  - It argues that weight sparsity "do[es] not support efficient deployment of MoE LLMs without
    specialized hardware" (§3.2).

**Routed-expert applicability (INFERRED).**
- `‖X_j‖` must be computed per expert over the tokens routed to it. A pooled statistic over all
  tokens would be wrong for experts that see a narrow input distribution.

---

## 4. RIA: relative importance and activations (code-level reference)

- **Paper:** "Plug-and-Play: An Efficient Post-training Pruning Method for Large Language Models"
  (Zhang, Bai, Lin, Zhao, Hou, Cannistraci), title as given in RIA-code `Readme.md:L3`.
  - The paper PDF was **not opened** in this task (OpenReview returned a verification page).
  - Equation numbers are therefore UNVERIFIED; the metric below is read from code.
- **Metric** (RIA-code `lib/prune.py:L239`):
  `S_ij = ( |W_ij| / Σ_i |W_ij| + |W_ij| / Σ_j |W_ij| ) · (‖X_j‖)^a`
  - The first term normalises by the column (input-channel) ℓ1 sum, the second by the row
    (output) ℓ1 sum.
  - The activation term is `sqrt(scaler_row)` raised to `a`.
  - Default `a = 0.5` (`main.py:L45`); default sparsity 0.5 (`main.py:L36`).
- **Channel reallocation for N:M** (`lib/prune.py:L243-L290`).
  - Input channels are re-ordered by summed score before the N:M mask is applied, and the
    permutation is kept only if the retained score improves (L254-L285).
  - Optional PyTorch semi-structured acceleration flag: `main.py:L43`.
- **Misstatement risk.** RIA is often summarised as "Wanda with relative importance".
  - With `a = 0.5` the activation term is `‖X_j‖^{0.5}`, not `‖X_j‖`, so it is not a drop-in
    multiplier of the Wanda score (code L237 vs L239).
- **Routed-expert applicability (INFERRED):** same per-expert statistics caveat as Wanda.

---

## 5. N:M sparsity, and 2:4 in particular (arXiv 2104.08378)

- **Pattern.** Every group of 4 consecutive values has at least 2 zeros, i.e. 50% sparsity
  (§3, "2:4 Sparsity and Its Benefits").
- **Storage.**
  - Non-zeros are stored compressed, plus **2-bit metadata per non-zero** giving its position in
    the group of 4 (§3.1).
  - Arithmetic from the paper (§3.1): for 16-bit values, 4 dense elements take 64 bits and the
    2:4 form takes `2·16 + 2·2 = 36` bits, about 44% saving. For 8-bit operands, about 38%
    saving.
  - Effective bits per *original* weight (INFERRED from the same formula):
    `(2·b + 2·2)/4 = b/2 + 1`.
    - FP16: 9 bpw. INT8: 5 bpw. 4-bit: 3 bpw. So 2:4 on 4-bit weights saves 25%, not 50%.
- **Hardware.** Sparse Tensor Cores "double math throughput" for matmuls whose first argument is
  a compressed 2:4 matrix (§1; §3.2).
- **Recipe.** Prune a densely trained model once, then repeat the original training session with
  the mask fixed and the same hyperparameters (§1, §4).
- **One-shot LLM variants.** SparseGPT §3.3 (choose `B_s = m`) and Wanda §3 (per-row M-groups)
  produce 2:4 masks without retraining.

### Common misstatements
- **"2:4 halves memory."** It does not.
  - The metadata costs 2 bits per kept value: 44% saving at FP16, 38% at INT8 (§3.1), 25% at
    4-bit (INFERRED above).
- **"N:M means N zeros out of M."** Conventions differ.
  - 2104.08378 and Wanda use "at most N non-zeros in M" (Wanda §3).
  - SparseGPT §3.3 phrases n:m as "every consecutive m weights should contain exactly n zeros".
  - For 2:4 the two readings coincide; for 4:8 they also coincide. For other ratios, check which
    convention a paper uses.

**Routed-expert applicability (INFERRED).**
- 2:4 is per-matrix and so applies to expert matrices.
- For memory-bound decode of routed experts, the saving is the storage arithmetic above, not the
  2× math claim.
- Whether a given runtime has 2:4 kernels for its quantized expert format is unknown for the
  formats in `quantization_formats.md`.
