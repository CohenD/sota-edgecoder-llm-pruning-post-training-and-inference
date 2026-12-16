# Speculative decoding: method reference

**Scope.** Exact speculative sampling (Leviathan; Chen), its acceptance and speedup algebra, typical
(lossy) acceptance, Medusa, EAGLE/EAGLE-2/EAGLE-3, MTP-as-draft (DeepSeek-V3), lookahead and
n-gram/prompt-lookup drafting, DFlash block-diffusion drafting, tree attention, MoE verification
cost, and where vLLM and SGLang implement each. Public, verified facts only.

**Sources verified on 2026-12-16.**

| Key | Source | Pin |
|---|---|---|
| Leviathan | Leviathan, Kalman, Matias, "Fast Inference from Transformers via Speculative Decoding" | arXiv:2211.17192 |
| Chen | Chen et al., "Accelerating Large Language Model Decoding with Speculative Sampling" | arXiv:2302.01318 |
| SpecInfer | Miao et al., "SpecInfer" | arXiv:2305.09781 |
| Medusa | Cai et al., "Medusa" | arXiv:2401.10774 |
| EAGLE | Li et al., "EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty" | arXiv:2401.15077 |
| EAGLE-2 | Li et al., "EAGLE-2: Faster Inference of Language Models with Dynamic Draft Trees" | arXiv:2406.16858 |
| EAGLE-3 | Li et al., "EAGLE-3: Scaling up Inference Acceleration ... via Training-Time Test" | arXiv:2503.01840 |
| Lookahead | Fu et al., "Break the Sequential Dependency of LLM Inference Using Lookahead Decoding" | arXiv:2402.02057 |
| DSV3 | DeepSeek-AI, "DeepSeek-V3 Technical Report" | arXiv:2412.19437 |
| DFlash | "DFlash: Block Diffusion for Flash Speculative Decoding" | arXiv:2602.06036 (v2) |
| Cascade | "Utility-Driven Speculative Decoding for Mixture-of-Experts" | arXiv:2506.20675 |
| Limits | "The Limits of Speculation: Bounding Speculative Decoding in Mixture-of-Experts" | arXiv:2609.22156 |
| EAGLE-repo | github.com/SafeAILab/EAGLE | `cb7e0841fe0c206c6ed74a197ad5e2a1f13f5a2b` |
| vLLM | github.com/vllm-project/vllm | `2bb0055ea8eb580baa5d77daab5cf565b9c191c7` |
| SGLang | github.com/sgl-project/sglang | `e7ff651c693ba4dcad6fb39dea157f1bbfaf5886` |

---

## 1. Exact speculative sampling

**Notation trap.** Leviathan uses **p = target, q = draft** (models M_p, M_q). Chen uses
**q = target, p = draft** (Chen Alg. 2). The formulas below use Leviathan's notation.

**Algorithm** (Leviathan Algorithm 1, "SpeculativeDecodingStep"):
1. Draft γ tokens autoregressively: `x_i ~ q_i(x)`.
2. Run the target on all γ+1 prefixes in parallel, giving `p_1 … p_{γ+1}`.
3. Draw `r_i ~ U(0,1)`. The number accepted is
   `n = min({i−1 | 1 ≤ i ≤ γ, r_i > p_i(x)/q_i(x)} ∪ {γ})`, i.e. token i is accepted with
   probability **min(1, p_i(x)/q_i(x))**.
4. If `n < γ`, sample the correction from the **residual** `p'(x) = norm(max(0, p_{n+1}(x) −
   q_{n+1}(x)))`. Otherwise sample a bonus token from `p_{γ+1}`.
5. Each step therefore emits between 1 and γ+1 tokens.

Chen Alg. 2 is the same scheme, with the residual written `(q − p)_+` (normalised positive part)
and the extra token when all K drafts are accepted. Chen states that output is distributed as the
target "within hardware numerics" (Chen §4.2; proof in Supplementary "Proofs", Theorem `thm:recovers_dist`). UNVERIFIED in this file: exactly how temperature / top-k / nucleus are applied to both distributions before the test. Check vLLM's sampler for the implemented behaviour.

**Acceptance-rate algebra** (Leviathan §3):
- `β_{x<t}`, the per-prefix acceptance probability, is
  `β = Σ_x min(p(x), q(x)) = 1 − D_LK(p, q)`. Here `D_LK = Σ|p − M| = 1 − Σ min(p,q)` with
  M = (p+q)/2 (Definition 3.2, Lemma 3.3, Theorem 3.5). **D_LK is the total-variation distance.**
- `α = E[β]` (Corollary 3.6).
- **Expected tokens per target call**, Leviathan Eq. 1:
  **E[#tokens] = (1 − α^{γ+1}) / (1 − α)**. This holds **under the simplifying assumption that
  the β's are i.i.d.** (§3.1), which gives a capped geometric distribution.
- **Walltime improvement**, Theorem 3.8: `(1 − α^{γ+1}) / ((1 − α)(γc + 1))`, where c is the
  draft/target time ratio per run. It assumes the γ+1 target evaluations run in parallel at the
  cost of one, and long generations. Corollary 3.9: if α > c, some γ improves walltime, by at
  least (1+α)/(1+c).
- **Arithmetic-operation increase**, Theorem 3.11:
  `(1 − α)(γĉ + γ + 1) / (1 − α^{γ+1})`, with ĉ the draft/target FLOPs-per-token ratio.
- Leviathan reports 2×-3× on T5-XXL with identical outputs (§1). Chen reports 2-2.5× on
  Chinchilla 70B with a 4B draft, K = 4, batch 1, and "almost 2.5×" on HumanEval (Chen §6.1).
  Chen hypothesises that the code gain comes from common sub-sequences, shorter tokens and
  temperature sharpening (Chen §6.2). In Chen, speedup plateaus or regresses as K
  grows: XSum was optimal at K = 3 (Chen §6.2 figure caption, §6.3).

**Common misstatements**
- "(1 − α^{γ+1})/(1 − α) is the speedup." It is the expected number of tokens per target forward
  pass, under the i.i.d.-β assumption. Speedup also needs the draft cost c (Theorem 3.8) and the
  assumption that verifying γ+1 tokens costs one target step. That assumption fails for MoE
  (§7 below).
- "Greedy speculative decoding uses min(1, p/q)." At temperature 0 both distributions are
  one-hot, so the test reduces to exact match with the target argmax (Lookahead §3.2 describes
  speculative-decoding verification as checking that the target output "exactly matches the draft
  token itself").

---

## 2. Typical (lossy) acceptance vs exact acceptance

- **Medusa typical acceptance** (Medusa §2.3.1): accept candidate token x if
  `p_orig(x | prefix) > min(ε, δ·exp(−H(p_orig(·|prefix))))`, with ε a hard threshold and δ an
  entropy-dependent threshold (adapted from Hewitt et al. truncation sampling). The first token is
  greedy and always accepted, and the **longest accepted prefix** among candidates wins.
- **This does not preserve the target distribution.** Medusa: "it is typically unnecessary to
  match the distribution of the original model". It is justified empirically by "a similar
  generation quality" (Medusa §1); the threshold ablation is in §3.3.2.
- Motivation (Medusa §2.3.1): implementations of rejection sampling showed "diminished efficiency
  as the sampling temperature increases". Medusa also states that "Even if their distributions
  align perfectly, the output of the draft model may still be rejected". (INFERRED caveat: that
  holds for the specific scheme Medusa describes, where draft and target are sampled
  independently. Under Leviathan's rule with p = q, min(1, p/q) = 1, so every draft is accepted
  (Leviathan Thm 3.5: β = Σ min(p,q) = 1). The quote is a frequently repeated misstatement when
  applied to standard speculative sampling.)
- vLLM's `rejection_sample_method` ∈ {`standard`, `synthetic`, `block`, `fly`}
  (`vllm/config/speculative.py:124, 609-616`). There is no Medusa-style typical mode at this pin.
  `block` is "block verification (Sun et al.)" (joint verification of the draft block), and `fly`
  is described as "lossy, entropy-gated".

---

## 3. Draft heads attached to the target

### 3.1 Medusa
- Head k, Medusa §2.1.1:
  `p_t^(k) = softmax(W_2^(k)·(SiLU(W_1^(k)·h_t) + h_t))`, `W_1 ∈ R^{d×d}` initialised to zero,
  `W_2 ∈ R^{d×V}` initialised to the LM head. Head k predicts token t+k+1.
- Losses (Medusa §2.2.1-2.2.2): Medusa-1, Eq. 1: `Σ_k −λ_k log p_t^(k)(y_{t+k+1})` with a frozen backbone. Medusa-2,
  Eq. 2: `L_LM + λ_0 L_Medusa-1` with joint training. Self-distillation (§2.3.2) is used when the
  training data does not match the model's output distribution.
- Candidates: the Cartesian product of per-head top-k values, verified with **tree attention**
  (§2.1.2). Example: top-2 × top-3 = 6 candidates.

### 3.2 EAGLE (feature-level autoregression)
- The drafter autoregresses on **second-to-top-layer features** (the hidden state before the LM
  head) **plus the token sequence advanced by one step**, to resolve sampling uncertainty
  (EAGLE §1, §3.1).
- Loss (EAGLE §3.2): `L = L_reg + w_cls·L_cls`. `L_reg = SmoothL1(f_{i+1},
  Draft(T_{2:i+1}, F_{1:i}))`, `w_cls = 0.1`. Training adds noise U(−0.1, 0.1) to target features.
- Draft size (EAGLE §4): 0.24B / 0.37B / 0.56B / 0.99B parameters for 7B / 13B / 33B / 70B
  targets, and **0.28B for Mixtral 8x7B**. One decoder layer.
- Verification uses a tree and multi-round speculative sampling (EAGLE §3.3, App. A.2).
- MoE result: Mixtral 8x7B Instruct, MT-bench, T = 0: **1.50× speedup, τ = 3.25** (EAGLE §4.1
  table). See §7 for the authors' explanation.

### 3.3 EAGLE-2 (dynamic draft tree)
- Observation (EAGLE-2 §3.2): the drafter is **well calibrated**, so its confidence approximates
  the acceptance rate. Acceptance is context-dependent, not only position-dependent (§3.1).
- Expansion (§4.1): node value `V_i = Π_{path} p_j ≈ Π_{path} c_j` (c = draft confidence).
  Expand the top-k nodes by value per layer.
- Reranking (§4.2): select the top-m nodes over the whole tree by value, ties going to shallower
  nodes. Flatten them, with an ancestor-only attention mask.
- No extra training beyond EAGLE.
- Reference defaults: `total_tokens=63, depth=5, top_k=8`
  (EAGLE-repo `eagle/model/cnets.py:479`).

### 3.4 EAGLE-3 (training-time test, multi-layer features)
- Changes from EAGLE (EAGLE-3 §1, §3):
  1. **The feature-regression loss is removed**; the drafter directly predicts tokens.
  2. **Training-time test**: multi-step generation is simulated during training. The drafter's
     own outputs `a` replace target features `g` at later steps, with adjusted causal masks
     (§3.2).
  3. Inputs fuse **low, middle and high-level** target features. They are concatenated to 3k
     dimensions and an FC layer reduces them to k (§3.1).
- Layer choice in the reference code: layers `{2, L//2, L−3}`
  (EAGLE-repo `eagle/model/modeling_llama_kv.py:1138`). Training concatenates the three hidden
  states (`eagle/traineagle3/cnets.py:717-720`).
- Reported: 3.0×-6.5× speedup and a 20-40% improvement over EAGLE-2. Speedup grows with draft
  training data (a "scaling law"), which EAGLE did not show (EAGLE-3 §1 contributions and scaling-law figure; §4 results).

### 3.5 MTP modules as drafter (DeepSeek-V3 §2.2)
- MTP module k, DSV3 Eq. 21-25:
  - `h'^k_i = M_k[RMSNorm(h^{k−1}_i); RMSNorm(Emb(t_{i+k}))]`;
  - `h^k = TRM_k(h'^k)`;
  - `P^k_{i+k+1} = OutHead(h^k_i)`;
  - `L_MTP = (λ/D) Σ_k L^k_MTP`.
  The embedding and output head are shared with the main model. The causal chain is kept, like
  EAGLE's, but the purpose is training-signal densification.
- Settings: **D = 1** (§4.2). λ = 0.3 for the first 10T tokens, then 0.1 for 4.8T (§4.2). MTP is
  discarded at inference by default (§2.2).
- As a drafter (DSV3 §5.4.3): second-token acceptance is **85-90%** across topics, giving
  **1.8× TPS**.
- vLLM MTP speculators: `vllm/v1/worker/gpu/spec_decode/mtp/`, `multi_module_mtp/`; model types
  listed at `MTPModelTypes` at `vllm/config/speculative.py:75-106`.

---

## 4. Draft-model-free drafting

- **Lookahead decoding** (Lookahead §3): based on Jacobi iteration over a fixed 2-D window. W is
  the lookahead size, N the lookback / n-gram size, G the maximum number of verification
  candidates. The lookahead branch generates n-grams from the Jacobi trajectory into an n-gram
  pool. The verification branch checks pool candidates whose first token matches. Greedy
  verification is exact match. For sampling, it "follows Specinfer to maintain output
  distribution but with multiple disjoint n-grams" (Related Work). The lookahead branch is forced to
  greedy, so only one-hot drafts need storing (§3.2). A proof is in the appendix ("Output
  distribution preserved disjoint n-gram verification"). Reported: 1.8× on MT-Bench and up to 4× in code completion with Lookahead Parallelism on
  8 GPUs (§1, §5.2). Its ablation includes transformers v4.37 prompt lookup as a baseline (§5.4).
- **Prompt-lookup / n-gram** (no paper; implementation reference). vLLM's `ngram` method matches
  the latest n-gram of length in `[prompt_lookup_min, prompt_lookup_max]` against the context.
  Both default to 5 if unset (`vllm/v1/worker/gpu/spec_decode/ngram/config.py:19-36`). GPU
  kernels are at `ngram/speculator.py:21-150` and `NgramGPUSpeculator` at L151-276. Such drafters have no draft distribution. vLLM's residual for a
  "one-hot draft" is the target distribution with the rejected draft token zeroed
  (`vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py:1013-1020`).
- **Leviathan §3.6** already notes that n-gram "approximation models" give non-zero α at
  negligible cost.

---

## 5. Block-diffusion drafting: DFlash (2602.06036)

- Speedup accounting, DFlash Eq. 1-3: latency per token `L = (T_draft + T_verify)/τ`.
  Autoregressive drafting costs `T_draft = γ·t_step`, while diffusion drafting costs
  `T_draft = t_parallel` (one forward pass for a block).
- Design (DFlash §4.1):
  - a lightweight block-diffusion drafter predicts all masked positions of a block in **one
    forward pass**;
  - it is conditioned on a **target context feature**: hidden states from several target layers
    are concatenated and projected;
  - that feature is **injected into K and V of every draft layer**, not only into the input (the
    "KV injection" contrasted with EAGLE-3's input fusion), and cached across iterations.
- Settings (DFlash §5):
  - 5 draft layers (8 for Qwen3-Coder);
  - block size 16 (10 for LLaMA-3.1);
  - 5 target layers uniformly between the 2nd and third-to-last;
  - training loss weights `w_k = exp(−(k−1)/γ)` (Eq. 4), with γ = 7 for block size 16, 5 for
    block 10, 4 for block 8 (App. A.1).
  - Training (App. A.1): AdamW, lr 6e-4, 6 epochs, gradient clip 1.0, cosine schedule, warm-up ratio 0.04, max
    sequence length 3072 (4096 for Qwen3-Coder), 512 random anchor positions per sequence. Each
    anchor starts a masked block (§4.2).
- Reported: average **4.9×** over autoregressive at T = 0 on Qwen3 instruct models, 2.4× over
  EAGLE-3 with tree size 16; 4.1× and 2.2× at T = 1 (§5.1). A 5-layer drafter *without* target features gets only ~2-3× (§4.1). Embedding and LM head are
  shared with the target and frozen (§4.2).
  - KV injection, App. A.3: `H_t = RMSNorm(W_c[H^(l1);…;H^(l5)])`; `K_i = [W_i^K H_t; W_i^K H_d]`, and
    likewise V. Target features bypass Q, the output projection and the FFN.
  - `W_c ∈ R^{D×5D}` is "the only extra parameterized component". That is ≈ 42 MB in BF16 for
    Qwen3.5-35B-A3B, D = 2048 (App. A.3).
- Implementations: vLLM `vllm/v1/worker/gpu/spec_decode/dflash/`, `dflash2/`. SGLang
  `python/sglang/srt/speculative/dflash_*.py`.

---

## 6. Tree attention verification

- **SpecInfer §4 "Token Tree Verifier"**: tree attention (Definition "Tree Attention") is the
  sequence attention computed for each node's root-to-node token sequence. All candidate
  sequences in a merged token tree are verified in **one** target pass using a tree-structured
  mask in place of the causal mask. Multi-step speculative sampling (MSS, `VerifyStochastic`) verifies each child node in turn.
  The arXiv source states that MSS rejects with uniformly lower probability than naive sampling.
  It defers the proofs to an earlier version (`gss_theorem.tex`), because the appendix with the
  distribution-equivalence theorem is commented out of the current build.
- Medusa §2.1.2 and EAGLE-2 §4.2 use the same ancestor-only mask.
- Code: SGLang tree construction `build_tree_kernel_efficient`
  (`python/sglang/srt/speculative/eagle_utils.py:296`) and sampling verification
  `tree_speculative_sampling_target_only` (imported at `eagle_utils.py:22`). vLLM EAGLE
  speculator `vllm/v1/worker/gpu/spec_decode/eagle/`.

---

## 7. Verification cost with MoE targets (sourced statements only)

- **EAGLE §4.1** (on Mixtral 8x7B): "MoE models typically require reading the weights of only two
  experts per token during vanilla autoregressive decoding. However, during the verification
  phase ..., processing multiple tokens may necessitate accessing the weights of more than two
  experts, contrasting with dense decoder-only models where all weights are read regardless of
  the number of tokens forwarded."
- **Cascade** (2506.20675, abstract and §1): "draft tokens collectively activate more weights,
  increasing data movement and verification time by **2-3×**". Static-K speculation caused up to a
  **1.5× slowdown** on Mixtral. A utility metric (token gain / verification cost) gates
  speculation, limiting worst-case slowdown to 5% vs a 54% loss for static K (Cascade §1
  contributions; vLLM implementation, five MoEs).
- **Limits** (2609.22156 §3.3), Qwen3-Coder-30B-A3B + EAGLE-3, A100 80GB, B = 1:
  - verification-latency model, Eq. 3: `T_T ≈ α·Ū + β`;
  - Eq. 4: `T_T = β_0(m) + α(m)·Ū + c·L_ctx + ε`, with `Ū` the layer-averaged **unique-expert
    union** over the m = K+1 verified positions (Eq. 5);
  - per-K in-sample R² 0.9669-0.9991, OOS MAPE 0.26-0.59% (§3.5). The pool is 925,752 rounds
    (appendix, verification-cost protocol);
  - the authors treat Ū as "an observed cost signal, not as a causally identified volume of
    traffic". Scope is limited to B = 1, where batching would add inter-sequence expert sharing
    (§7 Limitations).
- INFERRED: with expert offload or residency, each verification step must make every expert in
  the union over γ+1 tokens resident. The cost term that Leviathan treats as constant (one target
  step) then grows with γ. Choose γ by measured `E[tokens]/T_verify(γ)`, not by
  Leviathan Eq. 1 alone.

---

## 8. Implementation map (pins above)

| Component | vLLM | SGLang |
|---|---|---|
| Rejection sampler (standard accept test `log p > log u + log q`; residual `max(p − q, 0)` in log space) | `vllm/v1/worker/gpu/spec_decode/rejection_sampler.py:157` (class), `:268` (`_verify`); `rejection_sampler_utils.py:731-733` (test), `:1001-1012` (residual) | `python/sglang/srt/speculative/eagle_utils.py` |
| Methods enum | `vllm/config/speculative.py:113-124` (`ngram`, `draft_model`, `suffix`, `eagle`, `eagle3`, `mtp`, `dflash`, `dspark`, …) | `python/sglang/srt/speculative/` (`eagle_worker_v2.py`, `dflash_worker_v2.py`, `cpp_ngram/`, …) |
| Speculator implementations | `vllm/v1/worker/gpu/spec_decode/{eagle,mtp,ngram,dflash,suffix,...}/` | same directory |
| Routed-expert capture (useful for MoE verification analysis) | `vllm/config/aux_output.py:14-15`, `vllm/outputs.py:95` | `python/sglang/srt/state_capturer/routed_experts.py` |
