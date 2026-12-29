# Knowledge distillation for autoregressive LMs: method reference

**Scope.** Logit (Hinton) KD, forward vs reverse KL and generalized JSD, sequence-level KD,
on-policy distillation (GKD, MiniLLM), feature/representation distillation, and Minitron-style
distillation after structured pruning. Exact objectives, hyperparameters, reference code.
Public, verified facts only; no project results.

**Sources verified on 2026-12-16.** Papers were read from their arXiv LaTeX sources.
Equation numbers follow the paper's numbered display equations in document order.

| Key | Source | Pin |
|---|---|---|
| Hinton | Hinton, Vinyals, Dean, "Distilling the Knowledge in a Neural Network" | arXiv:1503.02531 |
| KimRush | Kim & Rush, "Sequence-Level Knowledge Distillation" | arXiv:1606.07947 |
| FitNets | Romero et al., "FitNets: Hints for Thin Deep Nets" | arXiv:1412.6550 |
| TinyBERT | Jiao et al., "TinyBERT" | arXiv:1909.10351 |
| MiniLLM | Gu et al., "MiniLLM: Knowledge Distillation of LLMs" | arXiv:2306.08543 |
| GKD | Agarwal et al., "On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes" | arXiv:2306.13649 |
| Minitron | Muralidharan et al., "Compact Language Models via Pruning and Knowledge Distillation" | arXiv:2407.14679 |
| Minitron-P | Sreenivas et al., "LLM Pruning and Distillation in Practice: The Minitron Approach" | arXiv:2408.11796 |
| TRL | github.com/huggingface/trl (version string `1.21.0.dev0`) | `b292ec4183b13bc8bfc0628df7a3fa5f8486deb2` |

---

## 1. Hinton logit distillation (Hinton §2)

- Softened softmax, Hinton Eq. 1: `q_i = exp(z_i/T) / Σ_j exp(z_j/T)`. T is "normally set to 1";
  the same high T is used for teacher and student during transfer, and the student uses T = 1
  after training (Hinton §2).
- Loss: a **weighted average of two cross-entropies**: (a) CE with the teacher's soft targets at
  temperature T, (b) CE with the hard labels at T = 1. Best results came from "a considerably lower
  weight on the second objective" (Hinton §2).
- **T² rule.** "Since the magnitudes of the gradients produced by the soft targets scale as
  1/T² it is important to multiply them by T² when using both hard and soft targets" (Hinton §2).
- Gradient, Hinton Eq. 2: `∂C/∂z_i = (1/T)(q_i − p_i)`. In the high-temperature limit with
  zero-mean logits, Eq. 4: `∂C/∂z_i ≈ (z_i − v_i)/(N T²)`, so distillation then reduces to
  logit matching `½(z_i − v_i)²` (Hinton §2.1).

**Misstatement to avoid.** "Hinton KD = minimize KL(student‖teacher)." Hinton's soft-target term
is cross-entropy with teacher targets, which equals KL(teacher‖student) up to the teacher-entropy
constant. That is the **forward** KL (definition in §2).

---

## 2. Forward KL, reverse KL, generalized JSD

Definitions (GKD §2, "KL-Based Divergences"): `D_KL(P‖Q) = Σ_c P(c) log(P(c)/Q(c))`. With P the
target (teacher) and Q_θ the model (student), `D_KL(P‖Q)` is **forward KL** and `D_KL(Q‖P)` is
**reverse KL**. Forward KL under an empirical data distribution is maximum likelihood.

Which is mode-seeking:
- **Reverse KL is mode-seeking.** GKD Appendix A.7 figure caption: "Reverse KL is mode-seeking as
  it forces Q_θ to be zero where P is zero ... forward KL is mode-covering". MiniLLM §2.1:
  "Minimizing reverse KLD has been shown to cause the mode-seeking behavior ... q_θ assigns high
  probabilities to p's large modes and ignore the small ones."
- MiniLLM §1/§2.1: forward KL "forces q_θ to cover all modes of p" and, with an under-capacity
  student, "overestimate[s] the void regions of p".

**Suspected error in a primary source.** GKD §2 body text says "minimizing the reverse and
forward KL results in mean and mode-seeking behavior". Read in order, that assigns
reverse → mean-seeking and forward → mode-seeking, which contradicts the paper's own Figure
caption (App. A.7) and MiniLLM. Cite the caption, not that sentence.

Generalized JSD, GKD Eq. 1, with `0 < β < 1`:

```
D_JSD(β)(P‖Q) = β·KL(P ‖ βP + (1−β)Q) + (1−β)·KL(Q ‖ βP + (1−β)Q)
```

GKD §2: `lim_{β→0} D_JSD(β)(P‖Q)/β = KL(P‖Q)` (citing Huszár 2015). The **gradients** behave like
forward KL near β = 0 and like reverse KL near β = 1. Note that D_JSD(β) itself → 0 as β → 0;
the forward-KL equivalence holds only after dividing by β.

Token-level sequence divergence, GKD Eq. 2:
`D(p_T‖p_S^θ)(y|x) := (1/L_y) Σ_n D(p_T(·|y_<n,x) ‖ p_S^θ(·|y_<n,x))`.

### TRL implementation of β (pin `b292ec4`)
- `trl/experimental/gkd/gkd_trainer.py:239-322` `generalized_jsd_loss`.
  - `beta == 0`: `F.kl_div(student_log_probs, teacher_log_probs, log_target=True)` (L279-280).
    PyTorch's `kl_div(input, target)` computes KL(target‖input), so this is KL(teacher‖student),
    i.e. **forward**.
  - `beta == 1`: KL(student‖teacher), i.e. **reverse** (L281-282).
  - Otherwise: mixture `log((1−β)·p_S + β·p_T)` via logsumexp (L286-290), then
    `β·KL(p_T‖M) + (1−β)·KL(p_S‖M)` (L294-298). This matches GKD Eq. 1 with P = teacher and
    Q = student. The code comment at L293 warns that the `kl_div` argument order is swapped
    relative to the paper.
  - Logits are divided by `temperature` (L271-273). No T² rescaling is applied.
  - **Pitfall.** `compute_loss` (L325-363) calls `generalized_jsd_loss` without a `temperature`
    argument, so the divergence is computed at T = 1. `GKDConfig.temperature` (default 0.9) only
    controls sampling.
- `trl/trainer/distillation_config.py:144-148, 390-398`: the `DistillationTrainer` β follows the
  same convention (0 = forward KL, 1 = reverse KL, 0.5 = standard JSD), but **defaults to 1.0
  (reverse KL)**. The docstring warns that this β is not GRPO's KL-penalty β.
- `trl/trainer/distillation_trainer.py:120-236` `_chunked_divergence_loss`: a memory-efficient
  JSD that never materialises the full logits and projects only unmasked completion positions on
  tiles. The mixture is `m = (1 − β) p_s + β p_t` (`trl/kernels/chunked_divergence.py:277`).
  Teacher and student may have different hidden widths; "only the vocabulary must match"
  (L215-216 comment). For cross-tokenizer distillation, TRL has `GOLDConfig.use_uld_loss`
  (Universal Logit Distillation; `trl/experimental/gold/gold_config.py:79-82`).

---

## 3. Supervised (word-level) and sequence-level KD

- **Supervised KD**, GKD Eq. 3: `L_SD(θ) = E_{(x,y)~(X,Y)} [ KL(p_T ‖ p_S^θ)(y|x) ]`. This is
  token-level forward KL on fixed sequences (ground truth or teacher-generated).
- **Sequence-level KD** (KimRush §3.2, unnumbered displays):
  `L_SEQ-KD = −Σ_t q(t|s) log p(t|s)`. It is intractable, so q is replaced by its mode,
  approximated with teacher beam search: `L_SEQ-KD ≈ −log p(t = ŷ | s)`. Recipe: (1) train the
  teacher, (2) beam-search the training set with the teacher, (3) train the student with ordinary
  NLL on the new data. Beam size K = 5 for generating distillation data (KimRush §4).
- In KimRush, the beam-1 mode carries only 1.3% (De→En) and 2.3% (Th→En) of the teacher's
  sequence probability mass (KimRush §3.2). A K-best list or Monte-Carlo sampling are mentioned
  as alternatives (footnote), "however in practice we found the (approximate) mode to work well".
- **Sequence-level interpolation** (KimRush §3.3): train on the teacher beam candidate closest to
  the reference, `ỹ ≈ argmax_{t∈T_K} sim(t, y)` (sim = smoothed sentence BLEU).
- In GKD's framing (§2), SeqKD = "supervised FT on teacher-generated outputs". TRL GKD exposes
  this as `seq_kd=True`: when the on-policy branch is not taken, the teacher generates the
  completions (`gkd_trainer.py:435-447`; `gkd_config.py:48-51`).

---

## 4. On-policy distillation

### 4.1 GKD (Agarwal et al.)
- On-policy KD, GKD Eq. 4:
  `L_OD(θ) = E_{x~X} [ E_{y~p_S(·|x)} [ KL(p_T ‖ p_S^θ)(y|x) ] ]`. There is **no backprop through
  the student's sampling distribution** (GKD §3.1). Student samples are drawn at temperature
  γ = 1 during training.
- GKD objective (GKD §3.1, boxed, unnumbered):
  `L_GKD = (1−λ)·E_{(x,y)~(X,Y)}[D(p_T‖p_S^θ)(y|x)] + λ·E_{x~X} E_{y~p_S(·|x)}[D(p_T‖p_S^θ)(y|x)]`.
  λ is the **student data fraction**. Supervised KD = (forward KL, λ = 0); on-policy KD =
  (forward KL, λ = 1).
- Algorithm 1: at each step draw u ~ U(0,1). If u ≤ λ, generate y from the student; otherwise
  sample (x, y) from the dataset. Then take a gradient step on D.
- RL + GKD, GKD Eq. 5:
  `E_x[(1−α)·E_{y~p_S^θ}[r(y)] − α·E_{y~p_S}[D(p_T‖p_S^θ)(y|x)]]`. The authors recommend reverse
  KL or JSD(0.9) when integrating with RLHF (GKD §3.2 Remark).
- Variants explored: forward KL, reverse KL, JSD(0.1/0.5/0.9); λ ∈ {0, 0.5, 1} (GKD §4).
  Reported finding: the best divergence is task-dependent. WMT used JSD(0.1) and the other tasks
  forward KL for the headline figure (GKD Fig. 1 caption). Mode-seeking divergences helped under
  temperature sampling, and the choice mattered less with greedy decoding (GKD §4.1).
- **TRL GKDTrainer** (`trl/experimental/gkd/`, experimental namespace at this pin):
  - `_maybe_generate` (`gkd_trainer.py:412-450`) implements Alg. 1: `random.random() <= lmbda`
    → student generates.
  - Defaults (`gkd_config.py:55-100`): `temperature=0.9`, `lmbda=0.5`, `beta=0.5`,
    `max_new_tokens=128`, `disable_dropout=True`, `seq_kd=False`.
  - `gkd_trainer.py:202-215`: with `lmbda=1.0, temperature=1.0` it warns that the config "is
    fully covered by `DistillationTrainer`".
- **TRL DistillationTrainer** (`trl/trainer/distillation_trainer.py:239-245`, stable namespace):
  fully on-policy (the student generates), generalized JSD with `beta` (default 1.0), optional
  vLLM generation (`use_vllm`, `distillation_config.py:109-139`), `learning_rate` default 1e-6
  (L187-190), `max_completion_length` default 512 (L64).

### 4.2 MiniLLM (Gu et al.)
- Objective, MiniLLM Eq. 1: `min_θ KL(q_θ ‖ p) = −E_{x, y~q_θ} log(p(y|x)/q_θ(y|x))`. This is
  **reverse KL at the sequence level**.
- Policy-gradient form, MiniLLM Eq. 2: `∇L = −E Σ_t (R_t − 1) ∇ log q_θ(y_t|y_<t,x)` with
  `R_t = Σ_{t'≥t} log(p(y_t'|·)/q_θ(y_t'|·))`.
- Stabilisers (MiniLLM §2.2):
  1. **single-step decomposition** (Eq. 3): the per-step term is computed exactly by summing over
     the vocabulary;
  2. **teacher-mixed sampling** (Eq. 4): `p̃ = α·p + (1−α)·q_θ`, with per-token importance weight
     approximation (Eq. 5); α = 0.2 throughout (MiniLLM §3.1);
  3. **length normalization** (Eq. 6) of the long-term reward.
- Algorithm 1: SFT warm start, then PPO-style clipping with ε = 0.2, plus a pre-training LM loss
  `L_PT` on a plain-text corpus added to the update (MiniLLM App. "Experimental Details / Training Details": lr 5e-6, batch 64,
  4 inner epochs, sampling temperature 1).
- Ablation: without teacher-mixing or length normalization the student reward-hacks (repeated,
  short or degenerate strings) (MiniLLM §3.4).

**Misstatement to avoid.** "On-policy distillation = reverse KL." GKD's on-policy KD (Eq. 4) uses
**forward** KL on student-sampled sequences. The data distribution (λ) and the divergence (β) are
independent axes. MiniLLM uses reverse KL *and* on-policy sampling.

---

## 5. Feature / representation distillation

- **FitNets** hint loss, FitNets Eq. 3:
  `L_HT = ½‖u_h(x; W_Hint) − r(v_g(x; W_Guided); W_r)‖²`, with a learned regressor r mapping
  student ("guided") features to teacher ("hint") width. Stage-wise: hint training first, then KD
  (FitNets §2.3). FitNets Eq. 2 is Hinton KD written with a weight λ on the soft term.
- **TinyBERT** layer-mapped distillation (TinyBERT §3.1). Eq. 6:
  `L_model = Σ_x Σ_m λ_m L_layer(f^S_m(x), f^T_{g(m)}(x))`, with mapping function g. Component
  losses:
  - attention-score MSE (Eq. 7) on the pre-softmax scores A;
  - hidden-state MSE with a learnable projection `MSE(H^S W_h, H^T)` (Eq. 8);
  - embedding MSE (Eq. 9);
  - prediction-layer soft CE `CE(z^T/t, z^S/t)` (Eq. 10).
- **Minitron intermediate-state loss** (Minitron §3): `L_is = (1/l) Σ_{k∈H} Σ_i Loss_k(h_t^{ki},
  h_s^{ki})`. Total `L = L_CLM + L_logits + α·L_is` with **dynamic `α = L_logits / L_is`**.
  Their ablation found L_is helps only when depth is pruned significantly (Minitron §4.3, best
  practices #6-#7).

---

## 6. Minitron-style distillation after structured pruning

From Minitron (2407.14679) and Minitron-P (2408.11796):
- Logit KD loss (Minitron §3): `L_logits = (1/l) Σ_k Loss(p_t^k(x,τ), p_s^k(x,τ))` with
  temperature-softmax p. Loss choices compared: KLD, MSE, cosine, reverse KLD. **Forward KLD was
  best for pruned base-model retraining** (Minitron §4.3 "Choice of Loss Function"). The paper
  cites MiniLLM/DistiLLM's R-KLD preference as specific to SFT/instruction-following.
- "Using L_logits alone results in the best performance"; the CE loss against ground truth is
  dropped (Minitron §4.3, best practices #5-#7). Minitron-P §3.4 repeats this: "logit-only
  distillation, minimizing the forward KL ... and ignore the LM cross-entropy loss altogether."
- Top-K teacher logit truncation: K ≤ 100 caused "a significant drop in accuracy"; larger K was
  no better than full logits (Minitron App. A.4).
- Lightweight retraining for candidate ranking: ~1.8B tokens (400 steps) (Minitron §2.3, §4).
  Final models: 94B tokens (Minitron §4.1 results table).
- Best practices list (Minitron §4.1): prefer width over depth pruning at ≤15B; single-shot
  importance; retrain "exclusively with distillation loss using KLD"; prune the final-stage
  (post multi-phase) checkpoint.
- **Teacher correction** (Minitron-P §2.1, §3.2): when the original pretraining data is
  unavailable, first fine-tune the teacher on the distillation dataset with ~100B tokens, 120
  warm-up steps, peak LR = 1/5 of the original. They report it can run in parallel with
  distillation.
- Distillation hyperparameters (Minitron-P Table "Hyperparameters used during distillation-based
  retraining"):

  | | Llama-3.1-Minitron | MN-Minitron |
  |---|---|---|
  | peak / min LR | 1e-4 / 1e-5 | 1e-4 / 4.5e-7 |
  | warm-up steps | 40 | 60 |
  | schedule | cosine | cosine |
  | global batch | 1152 | 768 |
  | context | 8192 | 8192 |
  | tokens | 94B | 380B |

---

## 7. Applicability to MoE coding models (INFERRED unless cited)

- INFERRED: after expert pruning the student shares the teacher's tokenizer and vocabulary.
  TRL's chunked JSD then applies directly, and it supports different hidden widths
  (`distillation_trainer.py:215-216`).
- INFERRED: Minitron's evidence for logit-only forward KL comes from dense models at ≤15B
  (Minitron §4). No source read here tests it on routed-expert pruning, so treat it as a prior,
  not a result.
- INFERRED: for code, GKD's finding that mode-seeking divergences help under temperature sampling
  (GKD §4.1) matters for pass@k sampled at T > 0. It matters less for greedy pass@1.
- INFERRED: on-policy distillation needs student generation inside the training loop.
  TRL's `use_vllm` colocate or server mode (`distillation_config.py:109-139`) is the documented
  route. For a large MoE teacher, the teacher forward pass on every student sample dominates the
  cost.
- INFERRED: feature distillation of MoE hidden states can target post-MoE-block residuals
  (TinyBERT Eq. 8 style). Routing-logit distillation is not covered by any source read here.
