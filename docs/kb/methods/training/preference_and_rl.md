# Preference optimisation and RL for LLMs (PPO, DPO, GRPO and variants, RLVR, MoE-RL): method reference

**Scope.** Exact objectives and published hyperparameters for RLHF-PPO (InstructGPT), DPO, GRPO
(DeepSeekMath), DAPO, Dr. GRPO, GSPO, DeepSeek-V3.2's GRPO modifications, RLVR (Tülu 3, R1), and
routing instability / routing replay in MoE RL. Includes how TRL's `GRPOTrainer` maps onto these.
Public, verified facts only.

**Sources verified on 2026-12-16.**

| Key | Source | Pin |
|---|---|---|
| PPO | Schulman et al., "Proximal Policy Optimization Algorithms" | arXiv:1707.06347v2 (PDF) |
| InstructGPT | Ouyang et al., "Training language models to follow instructions with human feedback" | arXiv:2203.02155 |
| DPO | Rafailov et al., "Direct Preference Optimization" | arXiv:2305.18290 |
| DSMath | Shao et al., "DeepSeekMath" (introduces GRPO) | arXiv:2402.03300 |
| Tulu3 | Lambert et al., "Tülu 3" (introduces the term RLVR) | arXiv:2411.15124 |
| R1 | DeepSeek-AI, "DeepSeek-R1" (Nature-version source) | arXiv:2501.12948 |
| DAPO | Yu et al., "DAPO" | arXiv:2503.14476 |
| DrGRPO | Liu et al., "Understanding R1-Zero-Like Training: A Critical Perspective" | arXiv:2503.20783 |
| GSPO | Zheng et al., "Group Sequence Policy Optimization" | arXiv:2507.18071 |
| R3 | Ma et al., "Stabilizing MoE Reinforcement Learning by Aligning Training and Inference Routers" | arXiv:2510.11370 |
| V3.2 | DeepSeek-AI, "DeepSeek-V3.2" | arXiv:2512.02556 |
| TRL | github.com/huggingface/trl | `b292ec4183b13bc8bfc0628df7a3fa5f8486deb2` |
| vLLM | github.com/vllm-project/vllm | `2bb0055ea8eb580baa5d77daab5cf565b9c191c7` |
| SGLang | github.com/sgl-project/sglang | `e7ff651c693ba4dcad6fb39dea157f1bbfaf5886` |

---

## 1. PPO and RLHF-PPO

- PPO clipped surrogate, PPO Eq. 7: `L^CLIP(θ) = Ê_t[min(r_t(θ)Â_t, clip(r_t(θ), 1−ε, 1+ε)Â_t)]`,
  with `r_t = π_θ/π_θold` and "say, ε = 0.2" (PPO §3). The combined objective adds a value loss
  and an entropy bonus (Eq. 9, c1, c2).
- Advantages: truncated GAE, PPO Eq. 11-12: `Â_t = δ_t + (γλ)δ_{t+1} + …`,
  `δ_t = r_t + γV(s_{t+1}) − V(s_t)`. Published Atari/MuJoCo settings use λ = 0.95, c1 = 1,
  c2 = 0.01 (PPO App. A tables).
- **InstructGPT reward model**, InstructGPT Eq. 1:
  `loss(θ) = −1/C(K,2) · E[log σ(r_θ(x,y_w) − r_θ(x,y_l))]`. K = 4…9 responses are ranked per
  prompt. All C(K,2) comparisons from one prompt go in **one batch element**, because shuffling
  them as separate data points overfit within one epoch (§3.5). Only 6B RMs were used, since 175B
  RM training "could be unstable" (§3.5). The RM is bias-normalised so that demonstrations score
  a mean of 0.
- **RL objective (PPO-ptx)**, InstructGPT Eq. 2:
  `E_{(x,y)~π_RL}[r_θ(x,y) − β log(π_RL(y|x)/π_SFT(y|x))] + γ E_{x~D_pretrain}[log π_RL(x)]`.
  The KL penalty is **per token, inside the reward**. The value function is initialised from the
  RM (§3.5). Values: **β = 0.02**, **γ = 27.8**, 8× more pretraining examples than RL episodes,
  256k episodes over ~31k unique prompts (App. C.4). "PPO" models have γ = 0.
- The pretraining mix exists to reduce the "alignment tax", i.e. regressions on SQuAD, DROP,
  HellaSwag and WMT (§1, §4.2).

---

## 2. DPO

- KL-constrained RL objective, DPO Eq. 3: `max_π E[r(x,y)] − β D_KL[π(y|x) ‖ π_ref(y|x)]`.
  Closed-form optimum, Eq. 4: `π_r(y|x) = π_ref(y|x) exp(r(x,y)/β) / Z(x)`. Reward
  reparameterisation, Eq. 5: `r(x,y) = β log(π_r/π_ref) + β log Z(x)`.
- **DPO loss**, DPO Eq. 7:

  ```
  L_DPO(π_θ; π_ref) = −E_{(x,y_w,y_l)~D} [ log σ( β log(π_θ(y_w|x)/π_ref(y_w|x)) − β log(π_θ(y_l|x)/π_ref(y_l|x)) ) ]
  ```

- Gradient (DPO §4): each pair is weighted by `σ(r̂_θ(x,y_l) − r̂_θ(x,y_w))`, with implicit reward
  `r̂_θ = β log(π_θ/π_ref)`. A naive version without this weighting degenerates (App. Table
  "unlikelihood").
- Defaults (DPO App. B): **β = 0.1** (0.5 for TL;DR), batch 64, RMSprop, lr 1e-6, linear warm-up
  over 150 steps.
- Length-normalised DPO (Tülu 3 §5, unnumbered display): divide each log-ratio by |y|.

**Misstatement to avoid.** "DPO needs no reference model." The loss (Eq. 7) requires π_ref
log-probs for both responses. DPO removes the separate reward model and on-policy sampling, not
the reference.

---

## 3. GRPO (DeepSeekMath §4.1)

- Objective, DSMath Eq. 3:

  ```
  J_GRPO(θ) = E_{q, {o_i}~π_old} (1/G) Σ_i (1/|o_i|) Σ_t { min[ ρ_{i,t} Â_{i,t}, clip(ρ_{i,t}, 1−ε, 1+ε) Â_{i,t} ] − β D_KL[π_θ‖π_ref] }
  ```

  with ρ the per-token ratio π_θ/π_old.
- **The KL is in the loss, not in the reward** (unlike InstructGPT Eq. 2). It uses the estimator
  of DSMath Eq. 4: `π_ref/π_θ − log(π_ref/π_θ) − 1` ("k3"; the paper calls it an "unbiased
  estimator ... guaranteed to be positive").
- **Outcome-supervision advantage** (DSMath §4.1.2): `Â_{i,t} = r̃_i = (r_i − mean(r))/std(r)`
  for every token of output i. Process supervision (§4.1.3):
  `Â_{i,t} = Σ_{index(j) ≥ t} r̃_i^{index(j)}`.
- Iterative GRPO (Algorithm 1): the reference model is reset to the current policy each outer
  iteration, and the RM is retrained with replay.
- DeepSeekMath-RL settings (§4.2): policy lr 1e-6, **KL coef 0.04**, **64 samples per question**,
  max length 1024, batch 1024, a single policy update per exploration stage.
- DeepSeek-R1 settings (R1 §2.1, §3.2.1): lr 3e-6, **KL coef 0.001**, rollout temperature 1,
  **G = 16**, max length 32,768 (65,536 after step 8.2k for R1-Zero), **clip ratio ε = 10** in the
  first RL stage of R1. The reference model is replaced every 400 steps, and 8,192 outputs per
  rollout are split into 16 minibatches with 1 inner epoch. "A lower value [of ε] can lead to the
  truncation of gradients for a significant number of tokens ... a higher value may cause
  instability" (R1 §3.2.1). R1 writes GRPO at the sequence level, with ratio π_θ(o_i|q)/π_old(o_i|q)
  (R1 §2.1 Eq.).

**Misstatement to avoid.** "GRPO normalises advantages by the batch std." DSMath normalises
**within each group** (per question). DeepSeek-V3.2 §3.1 instead uses `Â = R_i − mean(R)`, with
**no std division**.

### 3.1 DeepSeek-V3.2 modifications (V3.2 §3.1)
- GRPO restated with per-token ratio (Eq. 5-6), advantage `R_i − mean(R)`.
- **Unbiased KL** (Eq. 7): the k3 term is multiplied by `π_θ/π_old`. "The gradient of this KL
  estimator becomes unbiased". The original k3 gradient gives "disproportionately large, unbounded
  weights" when π_θ ≪ π_ref. For some domains (e.g. math), weak or no KL is better.
- **Off-policy sequence masking** (Eq. 8-9): mask `M_{i,t} = 0` when `Â < 0` **and** the
  sequence-mean `log(π_old/π_θ) > δ`. Here π_old is the inference engine's sampling probability,
  so the mask covers both minibatch staleness and train/inference kernel mismatch.
- **Keep Routing**: see §6.
- **Keep Sampling Mask**: store the top-p/top-k truncation mask from sampling and apply it to π_θ,
  so both policies share the action subspace.

---

## 4. GRPO variants

### DAPO (DAPO §3)
- Objective, DAPO Eq. 8: **token-level normalisation** `1/Σ_i|o_i|` over the group, decoupled
  clip `clip(ρ, 1−ε_low, 1+ε_high)`, **no KL term** (§2.3), subject to the dynamic-sampling
  constraint `0 < |{o_i correct}| < G`.
- Clip-Higher (§3.1): ε_low = 0.2, **ε_high = 0.28** (§4.1). Motivation: with ε = 0.2, a token at
  p = 0.01 can rise only to 0.012, while one at p = 0.9 is effectively unbounded.
- Dynamic Sampling (§3.2): over-sample and drop groups whose accuracy is 0 or 1, since their
  advantages are zero.
- Token-level PG loss (§3.3, Eq. 12).
- Overlong reward shaping, DAPO Eq. 13: zero penalty up to `L_max − L_cache`, then a linear
  penalty to −1 at L_max. Settings: L_max = 16,384, L_cache = 4,096, generation cap 20,480 (§4.1).
- Training (§4.1): AdamW, constant lr 1e-6, 20-step warm-up, prompt batch 512 × 16 responses,
  mini-batch 512 (16 gradient updates per rollout step).
- Rule reward, DAPO Eq. 7: +1 if equivalent, −1 otherwise.

### Dr. GRPO (DrGRPO §3.1-3.2)
- Two biases are identified in DSMath Eq. 3:
  1. **response-level length bias** from `1/|o_i|`. Correct (positive-advantage) answers get
     larger updates when short, and incorrect (negative-advantage) answers are penalised less when
     long.
  2. **question-level difficulty bias** from dividing by the group std, which up-weights
     near-all-correct and near-all-wrong questions.
- Fix: remove both terms. Implement the masked mean by dividing by a **constant** (e.g. the
  generation budget `MAX_TOKENS`) instead of `mask.sum()`. This recovers PPO with a Monte-Carlo
  return and an unbiased baseline (§3.2, App. A).
- The paper reports that several open-source PPO implementations already had the per-length
  normalisation (§3.1, listing/table "Many open-sourced PPO implementations contain length
  bias").

### GSPO (GSPO §4)
- Sequence-level ratio, GSPO Eq. 7: `s_i(θ) = (π_θ(y_i|x)/π_old(y_i|x))^{1/|y_i|}`, i.e. the exp
  of the mean token log-ratio. It is clipped at the sequence level (Eq. 5), with group-normalised
  Â_i (Eq. 6).
- Clip ranges are orders of magnitude smaller: GSPO uses left/right **3e-4 / 4e-4**, against
  GRPO's 0.2 / 0.27 baseline (§5.1).
- GSPO-token variant (Eq. 13-14) with stop-gradient on the sequence ratio.

### TRL `GRPOTrainer` mapping (pin `b292ec4`)
- Config defaults (`trl/trainer/grpo_config.py`):
  - `beta = 0.0` (no reference model loaded; L706-713, citing R1's 0.001);
  - `epsilon = 0.2` (L718-721), `epsilon_high` defaults to `epsilon`, with a DAPO 0.28 hint
    (L730-738);
  - `num_generations = 8` (L496-502), `num_iterations = 1` (μ; L714-717);
  - `importance_sampling_level = "token"`; `"sequence"` gives GSPO (L785-794);
  - **`scale_rewards = "group"`**; also `"batch"` or `"none"` (Dr. GRPO) (L814-825);
  - **`loss_type = "dapo"`**; also `grpo`, `dr_grpo`, `bnpo`, `cispo`, `sapo`, `luspo`, `vespo`
    (L826-856);
  - `off_policy_mask_threshold` = V3.2 δ (Eq. 9) (L1002-1010);
  - **`use_bias_correction_kl = True`** = V3.2 Eq. 7 (L1011-1019);
  - `router_aux_loss_coef` = MoE load-balancing loss weight (L460-467).
- Advantage (`grpo_trainer.py:3040-3064`): `rewards − group mean`, divided by `std + 1e-4` unless
  `scale_rewards="none"`.
- Loss (`grpo_trainer.py:3383-3420, 3450-3485`): token or sequence log-ratio. k3 KL
  `exp(ref−logp) − (ref−logp) − 1`, multiplied by the ratio when bias correction is on. Clip
  `[1−ε_low, 1+ε_high]`. Aggregation per loss type:
  - `grpo`: per-sequence mean, then batch mean;
  - `dr_grpo`: sum / (B · `max_completion_length`);
  - `dapo`: sum / global active tokens.

**Pitfall.** TRL's default `loss_type` is **not** `"grpo"`. A "GRPO" run with TRL defaults uses
DAPO token-level aggregation, no KL (β = 0), and group-std scaling.

---

## 5. RLVR and verifiable rewards for code

- **Term and objective** (Tülu 3 §6): RLVR "replaces the reward model with a verification
  function". The objective is `max E[v(x,y)] − β KL[π_θ ‖ π_ref]`, with `v = α` if correct and 0
  otherwise, **α = 10**, optimised with PPO. Tülu 3 applied RLVR to GSM8K, MATH and IFEval only.
  Code execution feedback is explicitly left to future work (footnote, citing RLEF).
- **DeepSeek-R1 rule-based rewards** (R1 §2.2): accuracy reward plus format reward
  (`<think>…</think>`), combined with equal weight. For code, "a compiler can be utilized to
  evaluate the model's responses against a suite of predefined test cases". Neural reward models
  are not used for reasoning tasks, because of reward hacking.
- **R1 code data** (R1 Supplementary): 5,151 Codeforces and 2,504 AtCoder problems. Test cases
  were generated by DeepSeek-V2.5-written generator programs and filtered in two phases: (1) drop
  cases that fail correct submissions; (2) keep subsets that catch incorrect submissions. The RL
  coding set has 17k competition problems and 8k bug-fix problems.
- R1 Supplementary "Reward Hacking": with a *helpful* reward model, the reward rose while
  CodeForces performance fell.
- INFERRED: for code RLVR, the test-case filtering procedure above is the main defence against
  false positives (weak tests). Its strength is not quantified in the sources read here.

---

## 6. MoE-specific RL issues: routing instability and replay

Three distinct mechanisms appear in primary sources. They are often conflated.

| Mechanism | Source | Routing cached from | Replayed in | Fixes |
|---|---|---|---|---|
| **Routing Replay** ("Recompute Routing Replay" in R3's terms) | GSPO §5.3 | π_old (training engine) | π_θ when computing ratios | expert set drift caused by policy updates |
| **Rollout Routing Replay (R3)** | R3 §4 | the inference engine during rollout | Recompute and Update stages | train/inference framework mismatch **and** update drift |
| **Keep Routing** | V3.2 §3.1 | the inference framework during sampling | training | the same; "adopted ... since DeepSeek-V3-0324" |

- **GSPO §5.3:** for the 48-layer Qwen3-30B-A3B-Base, "roughly 10% of the experts activated under
  the new policy π_θ ... are different from those under the old policy" after each update. This
  is more prominent in deeper MoEs and makes token-level ratios "fluctuate drastically". GRPO
  "necessitates the Routing Replay training strategy for the normal convergence of MoE RL". GSPO's
  sequence-level ratio "obviat[es]" it. Routing replay "incurs additional memory and communication
  overhead and can also limit the actual capacity of the MoE model".
- **R3 measurements** (R3 §3), Qwen3-30B-A3B, SGLang rollout vs Megatron training on 2,048 math
  problems:
  - estimated train/inference KL **1.535e-3 (MoE) vs 6.4e-4 (dense Qwen3-8B)**;
  - ~10% of router decisions differ;
  - **94% of tokens** differ in at least one layer;
  - mean ≈ 6 routers per token differ.
- **R3 replay mechanics** (R3 §4.1, Eq. 5-10): use the **inference top-K mask** `I_infer` with the
  **training logits** `s_train` in the softmax gate, `g_replay,i ∝ I_infer,i · exp(s_train,i)`,
  "to preserve gradient flow" into the router. Effects: KL drops to 7.5e-4 (§4.3), and end-to-end
  throughput falls by 3.45% (§5.4.1). Masks are held in CPU memory (§5.4.2).
- **V3.2 Keep Routing:** inconsistent routing "induces abrupt shifts in the active parameter
  subspace, which destabilizes optimization and exacerbates off-policy issues". Preserving
  sampling-time routing paths "was found crucial for RL training stability of MoE models".
- **Serving-engine support for capturing routing** (needed for R3 / Keep Routing):
  - vLLM `AuxOutputConfig.enable_return_routed_experts` (`vllm/config/aux_output.py:14-15`) and
    `CompletionOutput.routed_experts: np.ndarray  # [seq_len, layer_num, topk]`
    (`vllm/outputs.py:95`);
  - SGLang `python/sglang/srt/state_capturer/routed_experts.py`.
  - No routing-replay option was found in TRL at the pinned SHA (grep for routing/replay terms in
    `trl/`). The only MoE-specific GRPO knob is `router_aux_loss_coef`.

INFERRED (applicability):
- After expert pruning or adaptive-k routing, the rollout engine and the trainer must apply
  **identical** retained-expert sets and k. Otherwise the train/inference routing mismatch measured in R3
  grows by construction.
- R3's gate formula (Eq. 9) still lets the router learn. Replay therefore fixes *which* experts
  run without freezing the router.
- GSPO's claim that sequence-level ratios remove the need for replay was shown on Qwen3 MoE with
  GRPO as the baseline (GSPO §5.3). It is not shown for heavily pruned MoEs.
