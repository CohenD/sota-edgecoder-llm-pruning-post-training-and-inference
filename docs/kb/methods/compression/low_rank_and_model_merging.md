# Low-rank compression and weight-space model merging

**Scope:**
- **Post-training low-rank factorisation of linear layers:** FWSVD, ASVD, SVD-LLM.
- **Weight-space merging of fine-tuned checkpoints:** task arithmetic, TIES, DARE, model soups,
  plus the mergekit implementations.

Expert *merging* inside one MoE (MC-SMoE, HC-SMoE, …) is in `moe_expert_pruning_and_merging.md`.

**Sources verified on 2026-12-16.**

| Key | Source | Pin |
|---|---|---|
| FWSVD | Hsu et al., "Language Model Compression with Weighted Low-Rank Factorization", arXiv 2207.00112 | — |
| ASVD | Yuan et al., arXiv 2312.05821 | code `hahnyuan/ASVD4LLM` @ `863042743edb4c0dcc512a45534dea07df16b140` |
| SVD-LLM | Wang et al., arXiv 2403.07378 | code `AIoT-MLSys-Lab/SVD-LLM` @ `7538cca98880ff312a79a16252aab5a7b480fbe9` |
| TaskArith | Ilharco et al., "Editing Models with Task Arithmetic", arXiv 2212.04089 | — |
| TIES | Yadav et al., arXiv 2306.01708 | — |
| DARE | Yu et al., "Language Models are Super Mario", arXiv 2311.03099 | — |
| Soups | Wortsman et al., "Model soups", arXiv 2203.05482 | — |
| mergekit | `arcee-ai/mergekit` | @ `add55c029182bbbc6f45b8867eee160ff0195bfe` |

---

## 0. Rank arithmetic (INFERRED, used throughout)

- **Parameter count.** A dense `W ∈ R^{m×n}` stores `mn` values. A rank-`k` factorisation
  `W ≈ W_u W_v` with `W_u ∈ R^{m×k}` and `W_v ∈ R^{k×n}` stores `k(m+n)`.
- **Break-even.** Compression requires `k < mn/(m+n)`.
- **Parameter ratio.** Keeping a fraction `r` of parameters gives `k = r·mn/(m+n)`. This is the
  same formula as `num_s_after_trunc` in SVD-LLM (`SVDLLM.py:L221`) and the ASVD ratio
  `(km + kn)/(mn)` (2312.05821 §3.4).
- **Example.** A 4096×4096 matrix kept at 50% of its parameters has `k = 0.5·4096²/8192 = 1024`.
  - At equal parameters, ¼ of the singular directions survive, not ½.
  - So "50% compression" in SVD papers means rank `k = n/4` for square matrices.

---

## 1. FWSVD (arXiv 2207.00112)

- **Objective.** Weight each parameter by its estimated Fisher information
  `Î_{W_ij} = (1/|D|) Σ_d (∂L(d)/∂W_ij)²` (Eq. 3).
  Then solve `min_{A,B} Σ_ij Î_{W_ij}(W_ij − (AB)_ij)²` (Eq. 5).
- **Simplification.** "In general, weighted SVD does not have a closed-form solution" (§3).
  - The paper therefore shares one importance per row: `Î_i = Σ_j Î_{W_ij}`, `Î = diag(√Î_1, …)`.
  - It then solves `min ‖ÎW − ÎAB‖` (Eq. 6) by SVD of `ÎW`: `A = Î⁻¹U*S*` and `B = V*ᵀ`.
- **Requirements.** It needs task gradients, i.e. labelled data and a backward pass.

## 2. ASVD (arXiv 2312.05821)

- **Activation-aware transform** (§3.3). `WX = (WS)(S⁻¹X)` (Eq. 7). SVD is applied to `WS`, and
  `S⁻¹` is folded into `V`.
- **Choice of `S`.**
  - Diagonal `S_ii = ((1/n) Σ_j |X_ij|)^α` (Eq. 8). The paper picks `α = 0.5` with the
    absolute-mean method (§ ablation: "we chose α = 0.5 and the Absolute Mean Value method").
  - An alternative is Cholesky `S = L`, `LLᵀ = XXᵀ` (Eq. 9).
- **Sensitivity-based truncation rank** (§3.4). A per-layer rank search uses the parameter ratio
  `r = (km + kn)/(mn)`.
- **KV-cache.** Low-rank `W_k`/`W_v` let the intermediate (rank-`k`) activations be cached
  instead of K/V (§3.5; up to 50% KV-cache memory reduction is claimed in the abstract and §3.5).

**Reference implementation**
- **CLI defaults:** `asvd.py:L95-L127`. `--param_ratio_target -1`, `--alpha 0.5`,
  `--n_calib_samples 32`, `--scaling_method abs_mean`.
- **Activation statistic:** `act_aware_utils.py:L64-L75`. A forward hook accumulates
  `input.abs().mean(dim=-2)` per batch, i.e. a sum of per-batch means.
  - INFERRED: a global scale on `S` cancels in `(WS)·S⁻¹`, so the missing division by the batch
    count is harmless.
- **Decomposition:** `modules/svd_linear.py:L27-L75`.
  - `rank = int(numel·param_ratio) // (in + out)` (L42).
  - `S**alpha` (L52); `w·S` (L60).
  - **`torch.svd_lowrank(w, q=rank)`** (L65), which is a randomised, approximate SVD.
  - `V / S` (L70).

## 3. SVD-LLM (arXiv 2403.07378)

- **Objective** (Eq. 1): `min ‖WX − W'X‖_F`.
- **Truncation-aware whitening** (§3.1).
  - Choose `S` with `(S⁻¹X)(S⁻¹X)ᵀ = I`, i.e. `S` is the Cholesky factor of `XXᵀ`.
  - Take `SVD(WS) = UΣVᵀ`.
  - Set `W'_u = U·Trunc(Σ)^{1/2}` and `W'_v = Trunc(Σ)^{1/2}·Vᵀ·S⁻¹`.
- **Theory.**
  - Lemma 3.1 (Frobenius norm via trace).
  - Theorem 3.2: with Cholesky `S`, the loss from truncating `σ_i` equals `σ_i`.
  - Corollary 3.3: truncating the smallest singular values is loss-optimal, and the loss is
    `sqrt(Σ_{i>k} σ_i²)`.
  - The paper shows by example that ASVD's and FWSVD's scalings lack this property, so their
    smallest singular value need not be the cheapest to drop (§3.1).
- **Sequential low-rank update** (§3.2). Parameter update via LoRA-style fine-tuning of `W'_u`
  and `W'_v` after truncation.
- **Calibration.** 256 random WikiText-2 samples, "following ASVD" (§4).

**Reference implementation** (`SVDLLM.py`)
- **`profle_svdllm`** (L24-L74):
  - accumulates `XᵀX` per linear via hooks (L35);
  - Cholesky (L64). If that fails, adds `(−λ_min + 1e-6)·I` and retries (L67-L69).
- **`whitening`** (L187-L232):
  - `inv(S)`, with `+1e-6·I` if singular (L212-L216);
  - `svd(W·S)` (L220);
  - `k = int(m·n·ratio/(m+n))` (L221);
  - `V_k·S⁻¹` (L224); `√Σ` split into both factors (L227-L229).
- **CLI:** `SVDLLM.py:L507-L523`. Help text for `--ratio 0.2`: "means only keeping about 20%
  of the params". But **L523 sets `args.ratio = 1 − args.ratio`** before use, so `--ratio 0.2`
  keeps about 80%.
  - Whitening defaults: 256 samples, update 16 samples, dataset `wikitext2`.
- **Attention projections.** For square matrices the code uses `low_rank = int(hidden·ratio/2)`
  (`component/svd_llama.py:L130`), which is the same break-even formula with `m = n`.

### Common misstatements (low rank)
- **"SVD-LLM `--ratio 0.2` keeps 20% of parameters."** It removes 20% (see the L523 inversion
  above). The help string is wrong.
- **"ASVD uses exact SVD."** The reference code uses randomised `torch.svd_lowrank` (L65).
- **"Rank k at X% compression = X% of the singular values."** No. See §0: for square matrices,
  50% parameters means `k = n/4`.

**Routed-expert applicability (INFERRED).**
- Each expert is a small matrix (`d_model × d_ff_expert`), so the break-even rank
  `mn/(m+n)` is low.
- The whitening statistic `XXᵀ` is per expert and accumulates only over tokens routed to that
  expert. Cold experts get ill-conditioned Gram matrices, and the eigenvalue fix-up
  (`SVDLLM.py:L67-L69`) becomes the common path rather than the exception.
- MoE-specific low-rank decomposition (MoE-I²) is covered in `moe_expert_pruning_and_merging.md` §6.

---

## 4. Task arithmetic (arXiv 2212.04089)

- **Task vector:** `τ = θ_ft − θ_pre` (§2).
- **Edit:** `θ_new = θ + λτ`. "The scaling term is determined using held-out validation sets"
  (§2).
- **Operations** (§3–5):
  - negation `−τ` for forgetting;
  - addition `Σ_i τ_i` for multi-task;
  - analogies `τ_C + (τ_B − τ_A)`.
- **Requirement.** Fine-tunes must share the same pre-trained initialisation (§2).

## 5. TIES-Merging (arXiv 2306.01708)

**Algorithm 1** (§4.2) for task vectors `τ_t`:
1. **Trim.** Keep the top-`k`% magnitudes of each `τ_t` and zero the rest, giving `τ̂_t`.
2. **Elect sign.** `γ_m = sgn(Σ_t τ̂_t)` per parameter. This is the sign of the total mass, not a
   majority count.
3. **Disjoint merge.** `τ_m^p = (1/|A^p|) Σ_{t∈A^p} τ̂_t^p`, where `A^p = {t : sgn(τ̂_t^p) = γ_m^p}`.
   It averages only the agreeing, non-zero entries.
4. **Apply.** `θ_m = θ_init + λ·τ_m`.

**Defaults**
- **Validation-free recipe:** `k = 20`, signs by mass, disjoint mean, `λ = 1` (Appendix C,
  "the final selection of parameters for Ties-Merging is k=20, signs based on mass, the disjoint
  mean, and a λ value of 1").
- **Search result:** `k = 20` with `λ ∈ {0.9, 1.0, 1.1}` equivalent.
- **Baseline setting:** the paper compares against task arithmetic at its "recommended value of
  λ=0.4".

## 6. DARE (arXiv 2311.03099)

- **Drop And REscale** (§3.1, Eq. 1) on SFT delta `δ^t = θ_SFT − θ_PRE`:
  - `m^t ~ Bernoulli(p)`
  - `δ̃^t = (1 − m^t) ⊙ δ^t`
  - `δ̂^t = δ̃^t / (1 − p)`
- **Merging** (§3.2). DARE is a preprocessing step on each delta, followed by any merge (task
  arithmetic, TIES, …).
- **Claims.**
  - 90% or even 99% of SFT deltas can be removed (abstract, §4.2).
  - The rescale is essential (§4.4 "Importance of the Rescale Operation").
- **Precondition** (§4.6 "When Can DARE Be Used"). Deltas must have a small value range.
  - Example: taking WizardCoder-Python-13B's deltas against Llama-2-13b instead of its true base
    CodeLlama-13b-Python makes the ranges much larger and DARE infeasible.

## 7. Model soups (arXiv 2203.05482)

- **Uniform soup.** Average the weights of fine-tunes from the same pre-trained initialisation
  (§2).
- **Greedy soup.** Sort by held-out accuracy and add models sequentially, "keeping a model in
  the soup if accuracy on the held-out validation set does not decrease" (§2, Table 1 notes).

---

## 8. mergekit implementation (@ `add55c02`)

- **Method registry:** `mergekit/merge_methods/registry.py:L60-L129`.
  - `task_arithmetic`: no sparsification, no consensus.
  - `ties`: magnitude sparsification, consensus `sum`, `normalize=True`, `rescale=False`.
  - `dare_ties`: random sparsification, consensus `sum`, `rescale=True`.
  - `dare_linear`: random sparsification, no consensus, `rescale=True`.
  - `breadcrumbs`, `della`, … are also registered.
- **Shared parameters:** `generalized_task_arithmetic.py:L40-L64`.
  - `lambda` default 1.0 (L52).
  - Per-model `weight` has no default (L53-L57).
  - Per-model `density` defaults to 1.0 (L58-L63).
- **Core loop:** `generalized_task_arithmetic.py:L91-L145`.
  - Delta = model − base.
  - `sparsify(density, rescale_norm = l1 if rescale)` (L101-L112).
  - Multiply by `weight` (L117-L124).
  - Sign mask, then masked sum and masked-weight divisor (L126-L135).
  - Divide if `normalize` (L141-L142).
  - Times `lambda` (L143-L144).
- **Sign election:** `get_mask` (L148-L172). `"sum"` (default) takes the sign of the summed
  weighted deltas, i.e. TIES "mass". `"count"` takes the majority of signs.
- **DARE drop:** `sparsify.py:L118-L135` (`bernoulli`). The mask keeps each element with
  probability `density`, so `density = 1 − p`.
- **Rescale:** `rescaled_masked_tensor`, `sparsify.py:L23-L53`. It multiplies the masked tensor by
  `‖δ‖₁ / ‖m⊙δ‖₁` (tensor-level L1-norm matching).

### Common misstatements (merging)
- **"mergekit's DARE rescales by 1/(1−p)."** Not at this pin.
  - It rescales by the ratio of L1 norms over the whole tensor (`sparsify.py:L41-L53`).
  - INFERRED: in expectation this equals `1/(1−p)` for i.i.d. masks, but it is a
    data-dependent scalar per tensor, not the paper's constant.
- **"mergekit `density` = DARE `p`."** It is the keep probability `1 − p`
  (`sparsify.py:L130-L132`).
- **"TIES elects signs by majority vote."** The paper uses the sign of the summed trimmed deltas
  (Algorithm 1, "signs based on mass"). mergekit's default `"sum"` matches; `"count"` is the
  majority variant.
- **"TIES needs a tuned λ."** The paper's validation-free recipe is `k = 20`, `λ = 1`.
  Task arithmetic is the method whose recommended λ is 0.4.
- **"Weights in mergekit's TIES are a convex combination."** With `normalize=True` the divisor is
  the sum of weights of *agreeing* models per element (L133-L142), so each parameter gets its own
  normalisation.

**Routed-expert applicability (INFERRED).**
- Merging two fine-tunes of the same MoE base applies elementwise to expert tensors, and router
  rows are merged like any other weight.
- Merged expert weights and a merged router may no longer be consistent: routing statistics
  change, which none of these papers evaluates, as none reports MoE experiments.
- Merging checkpoints whose expert sets were pruned differently is undefined without an expert
  index alignment.
