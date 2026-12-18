# MoE expert pruning, merging, decomposition and dynamic skipping

**Scope:** compressing the routed-expert pool of a Mixture-of-Experts LLM. Covers:
- whole-expert pruning criteria (frequency, router mass, activation norm, REAP, MAN/MSAN, HOPE,
  RAZOR, EASY-EP, NAEE enumeration, OptEP, AIMER);
- expert merging (MC-SMoE, HC-SMoE, REAM, Sub-MoE, PuzzleMoE);
- intra-expert low-rank (MoE-I²);
- what happens after pruning (replacement operator, router calibration, short adjustment);
- dynamic expert skipping.

The project's prior-art matrix is `docs/research/prior_art.md`. This file adds method-level
detail and does not restate its result numbers.

**Sources verified on 2026-12-16** (arXiv HTML as fetched that day; code at the SHAs below).

| Key | Source | Pin |
|---|---|---|
| NAEE | Lu et al., "Not All Experts are Equal", arXiv 2402.14800 | code `Lucky-Lance/Expert_Sparsity` @ `16067c0dcbfbf86fc491d30017d023c5e5ae0a2f` |
| REAP | Lasby et al., arXiv 2510.13999 | code `CerebrasResearch/reap` @ `1970473c51ca3caeb98c10392f15b3a08a672974` |
| HOPE | Tseng et al., arXiv 2609.18916 (v3) | code `awslabs/HOPE` @ `f335c52d6dd2e97a3d2611c08b950386d43fb529` |
| MAN | Liu et al., "How to Score Experts for One-Shot MoE Expert Pruning", arXiv 2606.15716 | — |
| RAZOR | Song & Zheng, arXiv 2609.30465 | — |
| EASY-EP | Dong et al., arXiv 2504.06792 | — |
| OptEP | Markovic-Voronov et al., arXiv 2610.27123 | — |
| AIMER | Liu et al., arXiv 2603.18492 | — |
| SuperExp | Su et al., "Unveiling Super Experts", arXiv 2507.23279 | — |
| MC-SMoE | Li et al., "Merge, Then Compress", arXiv 2310.01334 | code `UNITES-Lab/MC-SMoE` @ `99b400f0d5b3be0015ebec4a5a80a7821be1aebd` |
| HC-SMoE | Chen et al., arXiv 2410.08589 | code `wazenmai/HC-SMoE` @ `bd77eba1b55ca58606a47e2d0807a24218da73c3` |
| REAM | Jha et al., arXiv 2604.04356 | — |
| Sub-MoE | Li et al., arXiv 2506.23266 | — |
| PuzzleMoE | arXiv 2511.04805 | — |
| MoE-I² | Yang et al., arXiv 2411.01016 | repo `xiaochengsky/MoEI-2` was **empty** when cloned |
| RouterKD | Hyeon & Do, arXiv 2603.02217 | — |
| PostAdj | Hyeon et al., arXiv 2609.06076 | — |
| Replace | Ali et al., "What We Keep of What We Forget", arXiv 2610.41366 | — |
| SkipBase | Steimle et al., "Don't Skip the Baseline", arXiv 2610.28369 | — |
| XBench | Benazir et al., "MoE-XBench", arXiv 2608.21693 | — |

**Shared notation.**
- Token `x`, top-k set `T(x)`.
- Gate `g_j(x)`, renormalised over `T(x)` unless stated otherwise.
- Expert output `f_j(x)`.
- Layer output `h(x) = Σ_{k∈T(x)} g_k(x) f_k(x)` (REAP Eq. 1).
- `X_j = {x : j ∈ T(x)}` is the set of tokens routed to expert `j`.

---

## 1. Frequency vs router mass vs activation: one formula for the classic criteria

MAN (2606.15716) §4.1–4.2 derives a single-expert damage proxy and a 3-parameter family.

- **Exact damage** of removing expert `j` on token `t` (Eqs. 3–6):
  `Δ_{j,t} = g_{j,t} f_{j,t} + ρ_{j,t}`.
  - `ρ_{j,t}` collects the renormalisation of the survivors and the contribution of the promoted
    replacement expert (Eq. 6).
- **Proxy** (Eq. 8): drop `ρ`, giving `D̂_j = Σ_t 1[j∈E_t] g_{j,t} ‖f_{j,t}‖₂`.
  - The approximation error is bounded by `Σ_t 1[j∈E_t] ‖ρ_{j,t}‖₂` (Eq. 9).
  - On ~0.5M C4 tokens, proxy and exact rankings overlap at about 0.95 or more in most cases,
    and at worst about 0.85 (Qwen3, 25%) (Fig. 3).
- **Family** (Eq. 10): `S_j(b,α,β) = (1/N_j^b) Σ_t 1[j∈E_t] g_{j,t}^α ‖f_{j,t}‖₂^β`.
  - `N_j` is the number of routed tokens; `b ∈ {0,1}`; `α, β ∈ {0,1,2}`.

| Criterion | (b, α, β) per MAN §4.2 | Meaning |
|---|---|---|
| Frequency | (0,0,0) | how often `j` is in top-k |
| SEER ("router mass", summed gate) | (0,1,0) | `Σ g_j` over routed tokens |
| EAN (expert activation norm) | (0,0,1) | `Σ ‖f_j‖` over routed tokens |
| REAP | (1,1,1) | mean of `g_j ‖f_j‖` over routed tokens |
| MAN (new) | (1,0,1) | mean `‖f_j‖` over routed tokens |
| MSAN (new) | (1,0,2) | mean `‖f_j‖²` over routed tokens |

- **Selection principle** (MAN §4.3, Fig. 4).
  - Cross-calibration overlap (C4 vs Evol-CodeAlpaca vs Tulu-3 math) rises most when switching
    from `b=0` to `b=1`: routing frequency is "a major source of calibration dependence".
  - Smaller `α` (gate-free) also increases overlap.
  - The rule: for task-agnostic pruning, prefer routed-token-averaged, gate-free activation
    scores (MAN, MSAN). For task-specific pruning, keeping frequency and gate information can
    help.
- **Code.** The same statistics exist in REAP-code `src/reap/pruning_metrics.py:L185-L198`:
  - `expert_frequency` = count;
  - `weighted_expert_frequency_sum` = router mass;
  - `ean_sum` = EAN;
  - `ean_mean` = MAN;
  - `weighted_ean_sum`;
  - `reap` = REAP.

**Common misstatements**
- **"Router-mass pruning and frequency pruning are the same up to scale."** No.
  - Router mass weights each routed token by `g_j` (α=1). Frequency counts tokens (α=0).
  - MAN Fig. 4 shows the two have different calibration sensitivity.
- **"REAP is a frequency-weighted criterion."** REAP divides by `|X_j|` (b=1). It is a
  *conditional* mean, explicitly so that rare but strong specialists are not pruned (REAP §4,
  Eq. 9 and the text after it).
- **"EAN = MAN."** EAN sums over routed tokens (b=0), so it scales with frequency. MAN averages
  (b=1).

---

## 2. REAP: router-weighted expert activation pruning (arXiv 2510.13999)

### Theory (§3)
- **Pruning error** of removing `j` (Eq. 7) is a *substitution* term `g_j f_j − g'_i f_i` (the
  promoted expert `i`) plus a renormalisation term.
  - With top-k routing, `‖g_j f_j − g'_i f_i‖ ≤ g_j (‖f_j‖ + ‖f_i‖)` (Eq. 8).
- **Merging with summed gates** (Eq. 3) replaces `(f_i, f_j)` with one `f̃` gated by `g_i + g_j`.
  - For `f̃ = α f_i + (1−α) f_j` and mixing ratio `r(x) = g_i/(g_i+g_j)`, the minimum error is at
    `α* = E[r]` (Eq. 5).
  - That error is `≈ E[(g_i+g_j)²] · Var[r] · E‖f_i − f_j‖²` (Eq. 6): "irreducible" whenever the
    router mixes the pair input-dependently and the experts differ.
- **Empirical support.** Measured on mean expert activations from 32 samples × 2048 tokens of C4
  (§3.3). Calls the effect "functional subspace collapse".

### Criterion (§4)
- **Eq. (9):** `S_j = (1/|X_j|) Σ_{x∈X_j} g_j(x) · ‖f_j(x)‖₂`. Prune the lowest `S_j` in each
  layer.

### Setup and defaults (§5)
- **Calibration size.**
  - Models ≤110B: 1,024 samples packed to 2,048 tokens.
  - Models ≥110B: 12,228 samples of up to 16,384 tokens, without packing.
- **Calibration data.** C4 and evol-codealpaca; ≥110B models additionally use xlam function
  calling (§5, "Models and data").
- **Pruning rates.** 25% or 50% of experts per layer, one-shot, no fine-tuning.
- **Seeds.** Three seeds for models ≤50B on coding and MC; one seed otherwise.

### Reference implementation (REAP-code)
- **Observer hook:** `src/reap/observer.py:L340-L395`.
  - Every expert is run on **every** token (`activations` buffer of shape `[E, tokens, d]`, L351).
    - Fused path: L353-L371. Loop path: L373-L382.
  - Router weights are not applied to the recorded activations (comment at L368-L369).
  - Selected experts come from `topk(router_logits, top_k)` (L356, L377).
- **Scores:** `src/reap/pruning_metrics.py:L172-L198`.
  - `routing_weights = softmax(router_logits)` (L172).
  - Optional renormalisation over the selected top-k (L175-L184).
    - `args.py:L141-L148` defaults the flag to `True` and documents it as conditional on
      `config.norm_topk_prob`.
  - `reap[i] = mean(ean_norm * active_router_weights)` over active tokens (L198).
  - Accumulated across batches by a Welford-style tracker weighted by per-batch counts
    (`metrics.py:L220-L280`; L209-L211 of `pruning_metrics.py`).
- **Selection:** `src/reap/prune.py:L84-L104`. `topk(saliency, n_experts_to_prune,
  largest=False)` per layer, i.e. a **uniform** per-layer budget.
- **Supported model classes:** `src/reap/model_util.py:L7-L120` (`MODEL_ATTRS`).
  - Qwen3-MoE, Llama-4, Mixtral, DeepSeek-V2, ERNIE-4.5 and GLM-4-MoE.

### Common misstatements and pitfalls
- **"REAP uses the model's real gate values."** In this code the gate used for scoring is a
  softmax over the raw router logits.
  - Selection is top-k over raw logits (`observer.py:L356,L377`; `pruning_metrics.py:L172`).
  - INFERRED: for routers whose real scoring is not softmax, or whose selection adds a bias,
    `g_j` and `T(x)` in the code are proxies, not the deployed routing.
    - Examples: sigmoid or sqrt-softplus scoring, or a selection-only bias such as
      DeepSeek-V4.1's (`docs/kb/deepseek-v41/arch_layer_by_layer.md` §4).
  - Port the observer to the model's routing function before trusting scores.
- **"Calibration cost is one forward pass."** The observer evaluates all `E` experts per token
  (`observer.py:L351, L370-L382`). For `E` = 384 that is 64× the routed-expert compute of top-6
  (INFERRED: 384/6).
- **Calibration data.** See `prior_art.md` rows 1–2 (HOPE, REAP) for the evidence that
  calibration domain changes which experts are retained.

**Routed-expert applicability (INFERRED).** Direct: the score is per expert per layer, and the
pruned checkpoint drops router rows and expert tensors. For fine-grained models, port the gate
and selection rule first (pitfall above).

---

## 3. HOPE: higher-order (pairwise) expert pruning (arXiv 2609.18916)

- **Objective.** Minimise the squared substitution error over the prune set `P` (Eq. 1).
  - Surrogate `Z = [Σ_{j∈P∩T(x)} g_j(x) ‖f_j(x)‖₂]²` (Eq. 2).
  - Theorem 1: squared substitution error `≤ (1+ρ)² Z`, with `ρ = max_k‖f_k‖/min_k‖f_k‖`.
- **QP.** `F_{ij} = (1/N) Σ_{x: i,j∈T(x)} g_i g_j ‖f_i‖ ‖f_j‖` (Eq. 3).
  - Theorem 2: `P* = argmin_p pᵀ F p`, s.t. `p ∈ {0,1}^E`, `Σ p = |P|`.
  - In practice `1/N` is replaced by the conditional `1/|X_{ij}|` "analogous to REAP" (§3.4).
- **Relation to REAP** (§3.5).
  - `F_kk = E[(g_k‖f_k‖)²]`, whereas `(S_k^REAP)² = E[g_k‖f_k‖]²`.
  - With off-diagonals zeroed, HOPE recovers REAP's prune set empirically (Fig. S4).
- **Solver** (§3.6). Continuous relaxation solved by a standard QP solver, then the top `|P|`
  entries are rounded to 1. Adds 1–2 s per layer.
- **Reference implementation (HOPE-code).**
  - `hope/solve.py:L15-L31`: `F = norm_prod_sums / coselect_counts`, i.e. the conditional
    normalisation.
  - `hope/solve.py:L34-L72`: SLSQP relaxation with bounds `[0,1]`, equality `Σb = num_ones`,
    then top-k rounding.
  - Statistics are collected by hooks in `hope/calibrate.py:L77-L216`.
- **Cost.** The calibration step is ~6–7% longer than REAP. The `E×E` matrix is negligible for
  128–256 experts (§5, limitations).
- **Misstatement.** "HOPE prunes pairs." It prunes single experts. The pairwise terms only enter
  the objective.
- **Routed-expert applicability (INFERRED).** The `F` matrix needs co-selection statistics.
  Pairs that are rarely co-selected get noisy entries, so more calibration tokens than REAP are
  needed (HOPE §5 says "marginally more data").

---

## 4. Other 2025–2026 selection criteria (verified abstracts and key equations)

- **RAZOR** (2609.30465).
  - Consensus `c(x) = Σ w_i f_i` (Eq. 1). Consensus residual `r_j = f_j − c`.
  - Exact single-deletion damage with survivor renormalisation and router refill (Prop. 2,
    Eq. 2): `δ_i = ‖w_i r_i − w_r r_r‖₂ / (1 − w_i + w_r)`.
  - Without refill (Prop. 3, Eq. 3): `δ_i = (w_i/(1−w_i)) ‖f_i − c‖₂`.
  - Prop. 1 shows gate times norm cannot identify the least harmful deletion.
  - Aggregates `δ` by conditional RMS under a layer-wise budget, forward passes only.
  - Abstract: evaluated on GLM-4.7-Flash, Qwen3.6-35B-A3B, DeepSeek-V4-Flash-0731 and Hy3; it
    states that "local exactness does not guarantee better joint pruning".
- **EASY-EP** (2504.06792) §4.
  - Per-token importance `c_{i,t} = g_{i,t} ‖e_{i,t}‖` (Eq. 7), justified by the triangle-
    inequality bound (Eq. 6).
  - Weighted by a token-contribution term `s_t` from the similarity of the hidden state before
    and after the MoE block (§4.3).
  - Score `I(E_i) = Σ_t c_{i,t} s_t` (Eq. 3). Multi-domain combination by normalised averaging
    (Eq. 4).
  - Few-shot domain demonstrations are used as calibration (abstract).
- **NAEE enumeration** (2402.14800) §3.2.
  - Per layer, choose the subset `C` of `r` experts minimising `‖F'(x,C) − F(x)‖_F` (Eq. 3) by
    exhaustive enumeration.
  - Calibration: 128 × 2048-token C4 sequences (§4); MATH training data for the task-specific
    variant.
  - Code `model/wrapper.py:L102-L126`: `itertools.combinations` over dropped sets; dropped
    experts get logit `−inf` before softmax/top-k/renormalise (L45-L52). Pruning slices router
    rows and experts (L129-L148).
  - INFERRED: feasible for 8 experts (`C(8,6) = 28` subsets). Infeasible for 384 experts.
- **OptEP** (2610.27123), abstract.
  - Continuous relaxation of the subset-reconstruction objective plus a reconstruction-based
    update of the retained weights.
  - Task-domain calibration; reports gains on Qwen3-30B-A3B, Qwen3-235B-A22B, GLM-4.5-Air and
    Mixtral-8x7B.
- **AIMER** (2603.18492) §4.2. Calibration-free, from weights only.
  - `AIMER = P/√(NQ)`, with `P = Σ‖W‖₁` and `Q = Σ‖W‖_F²` over gate, up and down projections, and
    `N` the parameter count (Eqs. 3–4).
  - Prune experts with **larger** AIMER (flatter weight magnitude). Scoring takes 0.22–2.06 s
    (abstract).
- **Super Experts** (2507.23279) §3.2.1, Eq. (6). A protect-list, not a pruning method.
  - Expert `e` in layer `l` is "super" if:
    - its maximum `down_proj` output magnitude `a_{l,e} > P_{99.5}` over all experts;
    - `a_{l,e} > a_max/10`;
    - and `l` is in the layers that form massive activations.
  - Abstract: pruning 3 of 6,144 experts in Qwen3-30B-A3B causes repetitive, uninformative
    output.
  - INFERRED: no frequency- or REAP-type score is guaranteed to rank these experts high. Check
    the protect-list separately.

---

## 5. Expert merging

| Method | Grouping signal | Merge rule | Router after merge |
|---|---|---|---|
| MC-SMoE (2310.01334) | router-logit cosine similarity (Eq. 1). Dominant experts = most frequently used, selected globally across layers after per-layer normalisation (§3.1) | frequency-weighted average `Σ α_i E_i / Σ α_i` (Eq. 2) after neuron-permutation alignment (§1, §3.1) | then "Compress": low-rank plus structured sparsity of merged experts, motivated by lower stable rank after merging (Eq. 3, §3.2) |
| HC-SMoE (2410.08589) | mean expert output over **all** calibration tokens, `o_j = E_x[E_j(x)]` (Eq. 4), Euclidean distance (Eq. 5) | weighted average with `Σ α_j = 1` (§3.2.3) | hierarchical clustering with average linkage (Eqs. 6–8, §3.2.2) |
| REAM (2604.04356) | `δ_g + δ̃_E`: router similarity plus cosine similarity of **gated** outputs (Eqs. 7–8) | REAP-salient experts are protected centroids; each absorbs up to `C` most-similar non-centroids ("pseudo-pruning"); permutation-aligned weighted average (Eq. 6) | removes router rows of non-centroids "following REAP" (Background, "Expert grouping and merging"); recomputes activations layer by layer after each merge ("sequential merging") |
| Sub-MoE (2506.23266) | K-means on cosine similarity of expert outputs | joint SVD of concatenated experts in a group with a shared `U`, frequency-based merge of expert-specific `V` (abstract) | — |
| PuzzleMoE (2511.04805) | element-wise redundancy and specialisation, dual masks | sparse element-wise merge; masks and signs bit-packed into unused exponent bits (abstract) | — |

- **Code pins.**
  - MC-SMoE merge: `mcsmoe/merging/grouping.py:L1587` (`merge_by_groups_with_usage_frequency_weighting`).
  - HC-SMoE clustering: `hcsmoe/merging/grouping_mixtral.py:L50` (linkage argument).
- **HC-SMoE pitfall.** The argparse default is `linkage="ward"` (`hcsmoe/merging-qwen.py:L49`),
  but the paper chooses average linkage (§3.2.2). The shipped run scripts pass
  `--linkage="average"` (`scripts/mixtral/run.sh:L14`, `scripts/qwen/run.sh:L14`). Running with
  defaults does not reproduce the paper.
- **MC-SMoE scope.** Evaluated on task-fine-tuned SMoEs (e.g. switch-base-32) in "downstream
  fine-tuning/inference scenarios" (§1); no Mixtral experiments.
- **Merging vs pruning.** REAP Eq. 6 is the formal argument that summed-gate merging has an
  irreducible error when `Var[r] > 0`.
  - REAM's response is to keep the gates of salient experts intact (centroids keep their own
    router rows) and merge only into them.
- **Routed-expert applicability (INFERRED).**
  - HC-SMoE's metric needs every expert evaluated on every calibration token, the same cost as
    REAP's observer.
  - Permutation alignment needs experts of identical shape, which holds for one layer's routed
    experts.

---

## 6. Intra-expert decomposition (low rank)

- **MoE-I²** (2411.01016). A three-stage pipeline (§3):
  1. **Inter-expert pruning** with a non-uniform per-layer ratio, chosen by "Layer-wise Genetic
     Search" and a "Block-wise KT-Reception Field" (§3.1).
  2. **Intra-expert low-rank decomposition** with per-expert ranks set from expert importance,
     with a smoothing factor (Eq. 3, §3.2). It extends SVD-LLM's truncation-aware whitening to
     MoE (§3.2).
  3. **LoRA fine-tuning** (§3.3).
  - Models: Qwen1.5-MoE-A2.7B, DeepSeek-V2-Lite, Mixtral-8×7B (abstract).
  - The linked repo was empty at clone time.
- **Sub-MoE** (row in §5) is a shared-basis (joint SVD) variant across a cluster of experts.
- **The low-rank arithmetic and SVD-LLM details** are in `low_rank_and_model_merging.md` §1–3.

---

## 7. After the mask: replacement operator, router calibration, short adjustment

- **The replacement operator is a separate decision** (2610.41366, abstract).
  - "Training-free expert pruning makes two decisions: which experts to remove, and what the
    layer computes when its router still selects a removed expert."
  - With the mask fixed, the survivors' gate scale is the largest effect.
  - On routers trained without top-k renormalisation, renormalising the survivors costs 0.8–8.5
    points. The paper proposes the "tilted novice" low-rank replacement and a five-item
    reporting checklist.
  - Agrees with `prior_art.md` row 23.
- **Router-only distillation** (2603.02217, abstract).
  - Attributes post-compression degradation to router–expert mismatch.
  - Router KD updates only the router by distilling the original model's next-token
    distribution on unlabeled calibration data.
  - Gains are larger for fine-grained MoEs.
- **Tiny post-compression adjustment** (2609.06076, abstract).
  - 3,000 C4 examples, 1 epoch of full fine-tuning, recovers 37.3% of the gap on average.
  - LM fine-tuning was more cost-effective than token-level KD in their setting.
- **Composition with quantization and KV compression** (2608.21693, abstract): "composable
  compression cannot be predicted from standalone technique" results.

---

## 8. Dynamic expert skipping (per-token k reduction)

- **NAEE skipping** (2402.14800 §3.3).
  - For top-2 with `w_{e1} < w_{e0}`, skip `e1` if `w_{e1} < β w_{e0}`.
  - `β` is set per layer to the **median** of `w_{e1}/w_{e0}` on calibration data, giving 1.2–1.3×
    speedup.
  - Generalised to top-k in Appendix A.2: keep the smallest prefix whose tail mass is ≤ `β` of
    the total.
  - Code: medians at `method/dynamic_skipping.py:L34-L65`; rule at `model/wrapper.py:L176`.
- **Controlled comparison** (2610.28369 §3, abstract).
  - NAEE, DiEP, MoDES and Ada-K at matched expert compute on Gemma4-26B-A4B, Qwen3-30B-A3B and
    Qwen3-VL, against **static** uniform k reduction.
  - The static baseline "is hard to outperform consistently".
  - The effective k at calibration can differ from the effective k at test.
  - Recommends calibration-free per-modality static k.
  - Agrees with `prior_art.md` rows 3, 5 and 8.
- **Misstatement.** "Median-β skipping halves expert compute." By construction it skips the
  second expert on about half of calibration tokens, **per layer**. Test-time skip rates can
  differ (2610.28369, abstract).

---

## 9. Notes against `docs/research/prior_art.md`

- **Lead 3 title.** `prior_art.md` says "Half the Experts, All the Code" is not the arXiv title
  of 2607.16721.
  - The arXiv HTML fetched on 2026-12-16 is titled "Half the Experts, All the Code: One-Shot
    Domain Pruning of Mixture-of-Experts LLMs for Coding" (author Anik Jha).
  - The HF papers index shows the same title. The prefix is part of the current title; an earlier
    version may have differed (unknown).
- **2606.15716 title.** The fetched HTML says "…A Systematic Formulation and Selection
  Principle". The HF index says "…A Unified Formulation…" (version difference).
  - The criteria (MAN, MSAN) are the same.
- **No other contradictions found** for the rows touched here (REAP, HOPE, NAEE, MC-SMoE,
  HC-SMoE, Sub-MoE, REAM, MAN, MoE-I², Super Experts, EASY-EP, 2603.02217, 2610.41366,
  2610.28369).
