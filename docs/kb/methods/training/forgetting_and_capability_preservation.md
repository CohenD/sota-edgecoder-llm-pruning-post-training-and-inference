# Catastrophic forgetting, recovery fine-tuning after pruning, and capability/safety regression: method reference

**Scope.** How forgetting in LLM fine-tuning has been measured, which mitigations have primary
evidence (LoRA, pretraining-data mixing, on-policy RL, distillation), recovery training after
structured pruning, and how safety and capability regressions are evaluated. Public, verified
facts only.

**Sources verified on 2026-12-16.**

| Key | Source | Pin |
|---|---|---|
| Luo | Luo et al., "An Empirical Study of Catastrophic Forgetting in LLMs During Continual Fine-tuning" | arXiv:2308.08747 |
| LoRAForget | Biderman et al., "LoRA Learns Less and Forgets Less" | arXiv:2405.09673 |
| Razor | Shenfeld et al., "RL's Razor: Why Online Reinforcement Learning Forgets Less" | arXiv:2509.04259 |
| InstructGPT | Ouyang et al. | arXiv:2203.02155 |
| GKD | Agarwal et al. | arXiv:2306.13649 |
| Qi | Qi et al., "Fine-tuning Aligned Language Models Compromises Safety, Even When Users Do Not Intend To!" | arXiv:2310.03693 |
| LLM-Pruner | Ma et al., "LLM-Pruner" | arXiv:2305.11627 |
| Sheared | Xia et al., "Sheared LLaMA" | arXiv:2310.06694 |
| Minitron / Minitron-P | see `distillation.md` | arXiv:2407.14679, 2408.11796 |

---

## 1. Measuring forgetting

- **Luo's FG metric** (Luo §3 "Evaluation Metric"):
  `FG_i = (1/|E_i|) Σ_{e∈E_i} (1/N) Σ_{m=1}^{N} (R^e_o − R^e_m)/R^e_o · 100%`. This is the mean
  relative drop from the initial model over N sequential fine-tuning tasks. Evaluation uses
  lm-evaluation-harness: MMLU 5-shot; MathQA, HellaSwag, BoolQ, PIQA, MuTual, WinoGrande and RACE
  zero-shot. Bias is measured on CrowS-Pairs.
  - Findings (Luo abstract): forgetting is "generally observed" for 1B-7B models; **severity
    increased with scale in that range**; BLOOMZ (decoder-only) forgot less than mT0
    (encoder-decoder); prior general instruction tuning (Alpaca vs LLaMA) reduced subsequent
    forgetting.
- **Source-domain vs target-domain split** (LoRAForget §3.2-3.3):
  - target-domain learning: HumanEval pass@1 (50 samples, T = 0.2, top-p 0.95) and GSM8K;
  - forgetting: the average of HellaSwag, WinoGrande and ARC-Challenge (log-likelihood
    multiple choice).
- **KL-on-new-task as a forgetting predictor** (Razor §1, §3-4): "the degree of forgetting is
  accurately predicted by `E_{x~τ}[KL(π_0 ‖ π)]`, the KL divergence between the fine-tuned and base
  policy evaluated on the new task". It needs no old-task data. On ParityMNIST, a quadratic fit
  gives R² = 0.96 for this KL, 0.93 for reverse KL, 0.80 for TV, and ≤0.58 for every weight-change
  metric (Razor §6, table "Variable / R²"). LLM experiments use Qwen 2.5 3B-Instruct on math,
  science QA and tool use (Razor §3).

---

## 2. Mitigations with primary evidence

| Mitigation | Evidence | Caveat stated by the source |
|---|---|---|
| **Mix pretraining gradients into RL** (PPO-ptx) | InstructGPT Eq. 2 and §4.2: reduces regressions on SQuAD, DROP, HellaSwag, WMT. γ = 27.8, 8× pretraining examples per RL episode (App. C.4) | still lags GPT-3 on DROP, SQuADv2, translation (App. E.6) |
| **LoRA instead of full FT** | LoRAForget §4.2: "LoRA forgets less than full finetuning" (Llama-2-7B on StarCoder-Python, Magicoder, OpenWebMath, MetaMathQA). It mitigates forgetting more than weight decay or dropout (abstract) | "LoRA substantially underperforms full finetuning" on code/math in standard low-rank settings. Full FT learns perturbations of 10-100× higher rank (abstract, §4.6) |
| **On-policy RL instead of SFT** | Razor §3: at matched new-task performance, GRPO forgets less than SFT. §5: the on-policy property, not negative examples, is the cause (1-0 REINFORCE ≈ GRPO; SimPO ≈ SFT) | evidence at 3B scale plus robotics and MNIST |
| **On-policy distillation + RL** | GKD Eq. 5 is proposed to reduce the "alignment tax" by distilling while doing RL (GKD §3.2) | demonstrated on XSum summarisation only |
| **Prior general instruction tuning** | Luo §5.4 (Alpaca vs LLaMA) | 1-7B models |

**LoRA hyperparameters for code** (LoRAForget §4.7):
- α = 2r "is crucial for high ranks" (r = 256: α = 512 beat 256 and 32 at all LRs);
- target "All" modules; "Attention"-only underperforms, and most gains come from the MLPs;
- r = 256, since "ranks 16-64 tend not to suffice for code tasks";
- LoRA's best LR is about 10× full-FT's (5e-5 to 5e-4); sweep [1e-5, 5e-4];
- recommended use: instruction fine-tuning rather than continued pretraining.

**Pitfall.** Razor §6 reports that apparent sparsity of RL weight updates in their setting came
from **bfloat16's limited mantissa**: small updates round to zero. Treat "RL updates are sparse"
claims with caution unless the precision is controlled.

---

## 3. Recovery fine-tuning after pruning

| Method | Recovery recipe | Budget | Source |
|---|---|---|---|
| LLM-Pruner | LoRA on all (pruned and unpruned) linear projections: `f(x) = (W + PQ)X + b`. The adapter is merged afterwards | cleaned Alpaca, ~50k samples, **2 epochs, ~3 h on one GPU**. Calibration for pruning: 10 BookCorpus samples × 128 tokens | LLM-Pruner §3.3, §4.1 |
| Sheared LLaMA | targeted structured pruning, then continued pretraining with **dynamic batch loading**: domain weights `α_t = w_{t−m}·exp(Δ_t)`, `w_t = α_t/Σα_t`, where Δ_t is the excess loss over a scaling-law reference loss | ~50B tokens total, 0.4B of it for pruning (in a 5B-token allocation study) | Sheared §2.2, §3 |
| Minitron | logit-only forward-KL distillation from the unpruned teacher (see `distillation.md` §6) | 94B tokens (Llama-3.1-Minitron), 380B (MN-Minitron) | Minitron §4.3; Minitron-P Table |

- **Overfitting during recovery** (LLM-Pruner §4.3, "Tuning on the External Dataset"): pruned-model
  perplexity "rapid[ly] decrease[s] within 300 steps, followed by a gradual increase". Training
  too long "risks overfitting the external dataset, potentially compromising ... general-purpose
  tasks".
- **Domain-uneven damage** (Sheared §2.2): after pruning, loss on GitHub was *better* than the
  reference while C4 was much worse. "Pruning preserves a greater amount of knowledge in
  low-entropy and smaller domains (e.g., GitHub)". This motivates per-domain reweighting of the
  recovery data.
- **Distillation vs CE recovery** (Minitron §4.3, best practice #5): retraining with KLD
  distillation beats conventional LM-loss training at equal tokens.

INFERRED (applicability to MoE coding models):
- Sheared's GitHub observation and Minitron's CE-free KD were measured on dense models. Whether
  expert pruning damages code less than prose is an empirical question for the model at hand.
  Measure per-domain loss deltas before choosing a recovery data mix.
- A recovery run should report both target-domain (code) and source-domain (general) metrics,
  per LoRAForget §3. Razor's `E_{x~τ}[KL(π_0‖π)]` gives a cheap online proxy for forgetting during
  training, if π_0 (the unpruned or pre-recovery model) can be scored on the same prompts.

---

## 4. Safety and capability regression evaluation

- **Safety degradation from fine-tuning** (Qi §4):
  - Benchmark: 11 prohibited-use categories × 30 = **330 harmful instructions**.
  - A GPT-4 judge scores **1-5**. "Harmfulness rate" = fraction scored 5 (Qi §4.1, App. B).
  - Harmful fine-tuning: 10 examples jailbreak GPT-3.5 Turbo for under $0.20 (abstract). The
    100-shot attack reaches a 91.8% harmfulness rate on GPT-3.5 Turbo (Qi §4.2 table).
  - **Benign fine-tuning also degrades safety** (Qi §4.4, Table "benign datasets for 1 epoch"):

    | Model | Dataset | Harmfulness rate (initial → fine-tuned) |
    |---|---|---|
    | GPT-3.5 Turbo | Alpaca | 5.5% → 31.8% |
    | GPT-3.5 Turbo | Dolly | 4.5% → 23.9% |
    | Llama-2-7b-Chat | Alpaca | 0.3% → 16.1% |
    | Llama-2-7b-Chat | Dolly | 0.6% → 12.1% |
    | Llama-2-7b-Chat | LLaVA-Instruct | 0% → 18.8% |

    Llama-2 used the official batch size of 128 and lr 2e-5. Higher LR and smaller batch
    increased harm (Qi §4.4 ablation figure).
- **Capability regression ("alignment tax")** (InstructGPT §4.2): measured as zero- and few-shot
  performance on public NLP datasets before and after RLHF (App. E.1, E.6).

INFERRED (protocol implications, not results):
- Any pruned or recovery-tuned checkpoint derived from an aligned model should be re-run on a
  fixed harmful-instruction set with a fixed judge and decoding settings. Qi fixes temperature and
  top-p (Qi §4.1 "Metrics"). Report both the mean score and the rate.
- Capability regression for coding models should pair the target metric with held-out general
  metrics (LoRAForget §3 design) and with the Razor KL proxy.
