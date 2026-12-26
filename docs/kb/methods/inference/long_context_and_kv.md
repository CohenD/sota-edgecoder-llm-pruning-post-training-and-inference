# Long context and KV cache: method reference

**Scope.** Attention variants that shrink the KV cache (MQA, GQA, MLA), bounded-window attention
(sliding window, StreamingLLM sinks), KV quantization (KIVI), KV eviction (H2O, SnapKV), RoPE
context extension (PI, NTK-aware, NTK-by-parts, YaRN, Dynamic scaling), and DeepSeek Sparse
Attention (lightning indexer). Per-token KV byte formulas are included. Public, verified facts only.

**Sources verified on 2026-12-16.**

| Key | Source | Pin |
|---|---|---|
| MQA | Shazeer, "Fast Transformer Decoding: One Write-Head is All You Need" | arXiv:1911.02150 |
| GQA | Ainslie et al., "GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints" | arXiv:2305.13245 |
| DSV2 | DeepSeek-AI, "DeepSeek-V2" (MLA) | arXiv:2405.04434 |
| DSV3 | DeepSeek-AI, "DeepSeek-V3 Technical Report" | arXiv:2412.19437 |
| DSV3.2 | DeepSeek-AI, "DeepSeek-V3.2" (DSA) | arXiv:2512.02556 |
| Mistral | Jiang et al., "Mistral 7B" | arXiv:2310.06825 |
| Streaming | Xiao et al., "Efficient Streaming Language Models with Attention Sinks" | arXiv:2309.17453 |
| KIVI | Liu et al., "KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache" | arXiv:2402.02750 |
| H2O | Zhang et al., "H2O: Heavy-Hitter Oracle for Efficient Generative Inference" | arXiv:2306.14048 |
| SnapKV | Li et al., "SnapKV: LLM Knows What You are Looking for Before Generation" | arXiv:2404.14469 |
| PI | Chen et al., "Extending Context Window of LLMs via Positional Interpolation" | arXiv:2306.15595 |
| YaRN | Peng et al., "YaRN: Efficient Context Window Extension of LLMs" | arXiv:2309.00071 |
| vLLM | github.com/vllm-project/vllm | `2bb0055ea8eb580baa5d77daab5cf565b9c191c7` |

---

## 1. Shrinking K/V per token: MQA, GQA, MLA

### 1.1 MQA (Shazeer 2019)
- Definition (MQA §3): MQA is "identical [to MHA] except that the different heads share a single
  set of keys and values".
- Incremental-decoding analysis: the memory-to-arithmetic ratio is Θ(n/d + 1/b) for MHA
  (§2.4.1) and Θ(1/d + n/(dh) + 1/b) for MQA (§3.1). n is sequence length, d model dim, h heads,
  b batch. MQA cuts the n/d term by a factor of h.
- Measured on WMT14 en-de, TPUv2: decoder 46 µs/token (MHA) vs 3.8 µs/token (MQA). Quality is
  "slightly worse than the baseline" (§4.2-4.3). The FFN was widened from 4096 to 5440 to match
  parameters (§4.1).

### 1.2 GQA (Ainslie et al. 2023)
- Definition (GQA §2.2): query heads are split into **G groups**, each sharing one K head and one
  V head. GQA-1 = MQA and GQA-H = MHA.
- **Uptraining** (§2.1): convert an MHA checkpoint by **mean-pooling** the K and V projection
  matrices within each group. This beat picking one head or random init. Then continue
  pre-training for a proportion α of the original steps. α = 0.05 took ≈ 600 TPUv3 chip-days
  for T5-XXL (§3.1). GQA is already reasonable without uptraining, while MQA needs it (§3.3).
- They chose 8 groups (§3.3). MQA/GQA were applied to decoder self- and cross-attention only, not
  encoder self-attention (§3.1). Experiments are on encoder-decoder T5 only (Limitations).

### 1.3 MLA (DeepSeek-V2 §2.1)
- **Low-rank joint KV compression** (DSV2 Eq. 9-11): `c_t^KV = W^DKV h_t ∈ R^{d_c}`,
  `k_t^C = W^UK c_t^KV`, `v_t^C = W^UV c_t^KV`. Only `c_t^KV` is cached. "W^UK can be absorbed
  into W^Q, and W^UV can be absorbed into W^O" (§2.1.2).
- Queries are also compressed (Eq. 12-13, `d_c'`) to save training activations. This does not
  reduce the KV cache.
- **Decoupled RoPE** (§2.1.3, Eq. 14-19). RoPE on `k^C` would put a position-dependent matrix
  between W^Q and W^UK and block absorption. MLA therefore adds multi-head RoPE queries
  `q^R_{t,i} ∈ R^{d_h^R}` and **one shared RoPE key** `k^R_t = RoPE(W^KR h_t) ∈ R^{d_h^R}`. Heads
  use `q = [q^C; q^R]`, `k = [k^C; k^R]`, with softmax scale `1/sqrt(d_h + d_h^R)` (Eq. 18).
- **KV cache per token** (DSV2 Table "KV cache per token", elements, "regardless of the storage
  precision"):

  | Mechanism | Elements per token |
  |---|---|
  | MHA | `2·n_h·d_h·l` |
  | GQA | `2·n_g·d_h·l` |
  | MQA | `2·d_h·l` |
  | MLA | `(d_c + d_h^R)·l ≈ (9/2)·d_h·l` |

  With d_c = 4·d_h and d_h^R = d_h/2, MLA equals "GQA with only 2.25 groups" (§2.1.4).
- Settings:
  - DeepSeek-V2 (§3.1.2): l = 60, n_h = 128, d_h = 128, **d_c = 512**, d_c' = 1536, **d_h^R = 64**.
  - DeepSeek-V3 (DSV3 §4.2): l = 61, n_h = 128, d_h = 128, d_c = 512, d_c' = 1536, d_h^R = 64.
  - DSV2 claims a 93.3% KV cache reduction vs DeepSeek 67B (§1). Deployment additionally quantized
    KV to "6 bits on average" (§3.2.3).
- **MHA vs MQA modes of MLA** (DSV3.2 App. A, figure caption): "the MHA mode is used for training
  and prefilling, while the MQA mode is used for decoding". The MQA mode is the absorbed form, in
  which each latent `c` acts as one KV entry shared by all query heads.

### 1.4 Per-token KV bytes (INFERRED arithmetic from the formulas above)
`bytes/token = elements/token × bytes/element`. For MLA under vLLM's sparse-FlashMLA FP8 layout
the element count is not the whole story; see §6.

| Example | Arithmetic | Result |
|---|---|---|
| DeepSeek-V3 MLA, BF16, 61 layers | (512 + 64) × 2 B × 61 | 70,272 B ≈ 68.6 KiB / token |
| Same, 128K tokens | 70,272 × 131,072 | ≈ 8.58 GiB |
| Hypothetical MHA with V3's n_h = d_h = 128, BF16 | 2 × 128 × 128 × 2 B × 61 | 3,997,696 B ≈ 3.81 MiB / token (57× MLA) |
| GQA, 8 KV heads, d_h = 128, 48 layers, BF16 (generic) | 2 × 8 × 128 × 2 × 48 | 196,608 B = 192 KiB / token |

- The MTP module's attention (DSV3 §2.2) adds one more layer's cache only when it is used as a
  drafter (INFERRED).
- Expert count does not appear in any formula: **KV size is independent of MoE sparsity**
  (INFERRED from the formulas above).

---

## 2. Bounded windows

### 2.1 Sliding-window attention and rolling buffer (Mistral 7B §2)
- Each token attends to at most W tokens of the previous layer. Information propagates up to
  W × layers. With W = 4096 the theoretical span is "approximately 131K tokens" (§2,
  32 layers × 4096 = 131,072 by INFERRED arithmetic).
- **Rolling buffer cache**: K/V for position i go to slot `i mod W`, overwriting older entries,
  so cache size is bounded by W (§2, figure "Rolling buffer cache"). Prompts can be prefilled in
  chunks (§2 "Pre-fill and Chunking").
- 2× speedup over vanilla attention at 16K with W = 4096, using FlashAttention/xFormers changes
  (§2).

### 2.2 StreamingLLM: attention sinks (Xiao et al.)
- Observation (§3.1): window attention collapses once the **initial tokens** are evicted. LLMs
  put large attention mass on initial tokens "irrespective of their relevance". The authors
  attribute this to softmax needing to sum to one ("attention sink"). Replacing the first four
  tokens with "\n" still restores perplexity, so position matters more than semantics.
- Method (§3.2): keep **4 initial "sink" tokens** plus a rolling window of recent tokens.
  Positions are assigned **within the cache**, not in the original text: cache [0,1,2,3,6,7,8]
  decoding the 9th token gets positions [0..7]. For RoPE, **keys are cached before rotation**
  and re-rotated each step.
- Pre-training with one dedicated learnable sink token allows streaming with a single sink
  (§3.3, 160M-parameter models).
- Up to 22.2× speedup over sliding-window-with-recomputation (§4.5).
- **Limitation, often misread** (App. A "Limitations"): StreamingLLM "does not extend the
  models' context window or enhance their long-term memory". Content outside the cache is gone.

---

## 3. KV quantization: KIVI
- Finding (KIVI §3.1-3.2):
  - **key cache: quantize per-channel; value cache: per-token**;
  - the key cache has persistent channel-wise outliers;
  - value quantization error matters per token, because attention output is a per-token-weighted
    sum of V;
  - fake 2-bit with K per-token / V per-token collapses (e.g. Llama-2-13B CoQA 52.93 vs 63.53 for
    K per-channel / V per-token; §3.1 table).
- Streaming algorithm (§3.3):
  - keys are split into a quantized grouped part and a **full-precision residual** of up to
    R tokens;
  - once the residual reaches R, it is quantized per-channel and appended;
  - values use a FIFO queue of R full-precision tokens, and popped tokens are quantized
    per-token.
- Settings (§4.1): **group size G = 32, residual length R = 128**.
- Reported (§1): 2.6× lower peak memory for Llama-2-7B, up to 4× larger batch, and 2.35×-3.47×
  throughput. GSM8K needed 4-bit KIVI on some models (§4.2).

---

## 4. KV eviction

### 4.1 H2O (heavy-hitter oracle)
- Observation (H2O §3): accumulated attention scores follow a power law. A small set of
  "heavy hitter" tokens (H2) gets most of the attention mass and correlates with token
  co-occurrence. Removing them hurts badly.
- Policy (§4): keep the H2 tokens, by **accumulated attention score**, plus the **most recent**
  tokens; evict greedily each step. It is formalised as dynamic submodular maximisation, with an
  informal guarantee for the greedy algorithm (§4.2). "H2O evenly assigns the caching budget to
  H2 and the most recent KV" (§5 Baselines).
- Reported (abstract): with "20% heavy hitters", throughput rises up to 29× vs DeepSpeed
  Zero-Inference and HF Accelerate, and 3× vs FlexGen, on OPT-6.7B / OPT-30B.
- Caveat (INFERRED): accumulated-score eviction needs attention probabilities, which fused
  FlashAttention-style kernels do not materialise.

### 4.2 SnapKV
- Algorithm (SnapKV §4):
  - the prompt is split into a prefix plus an **observation window** `L_obs` at the end
    (Eq. 1);
  - **voting**: sum the softmax attention of the window's queries over prefix positions, per
    head (Eq. 2-3); keep the top-k with `k = ⌊p × L_prefix⌋`;
  - **1-D pooling** over the votes clusters neighbouring positions, so that retained tokens keep
    local context (§4.3);
  - the kept prefix KV is concatenated with the full observation-window KV (listing in §4.1).
- **Scope, often misstated**: the reference listing asserts the prompt phase
  (`key_states.shape[-2] == query_states.shape[-2]`). SnapKV compresses the **prompt** KV once.
  Generated tokens are not evicted.
- Reported (abstract): 3.6× generation speed and 8.2× memory efficiency at 16K input. 380K
  tokens on one A100-80GB with prompt KV capped at 1024 for NIAH (§5.1).

---

## 5. RoPE context extension

Notation follows YaRN §2: `θ_d = b^{−2d/|D|}`, wavelength `λ_d = 2π b^{2d/|D|}` (YaRN Eq. 8),
`s = L'/L`.

| Method | Definition | Source |
|---|---|---|
| **PI** | `f'(x, m) = f(x, mL/L')`: positions are scaled down to the pre-trained range | PI §2.3 Eq. 5 |
| **NTK-aware** | change the base: `b' = b · s^{|D|/(|D|−2)}` (scales high frequencies less, low more) | YaRN §3.1, App. A.2 |
| **NTK-by-parts** | `r(d) = L/λ_d`; ramp `γ(r)` = 0 if r < α, 1 if r > β, linear between; `h(θ_d) = (1−γ)θ_d/s + γθ_d`, `g(m) = m` | YaRN §3.2 (Definition) |
| **YaRN** | NTK-by-parts + attention temperature `softmax(q·k/(t·sqrt(|D|)))`, with `sqrt(1/t) = 0.1 ln(s) + 1` | YaRN §3.3, Eq. `eq:attention_scaled`, `eq:yarn_t` |
| **Dynamic scaling** | per forward pass, `s = max(1, l'/L)` with l' the current length | YaRN §3.4 |

- **PI facts**:
  - extended LLaMA to 32768 within 1000 fine-tuning steps (PI abstract, §1);
  - the interpolation bound (Theorem 2.1, Eq. 6, App. A) is ≈ `d·max|h_j|/294.73` for c = 10000,
    vs the much looser extrapolation bound from RoPE (§2.3);
  - direct fine-tuning without PI raised the effective window only from 2048 to 2560 after
    > 10,000 batches (§1).
- **YaRN facts**:
  - α = 1, β = 32 recommended for Llama (§3.2);
  - the `0.1 ln s + 1` fit came from LLaMA 7B-65B without fine-tuning (§3.3);
  - training (§4.1): s = 16 for 400 steps at batch 64 on 64K PG19 chunks; s = 32 continued for
    200 more steps; "less than ~0.1% of the original pre-training data" (§1);
  - PI-based fine-tunes topped out around s ≈ 8 (§3.1).
- **Temperature is applied to both q and k (common misstatement).** YaRN implements the
  temperature as a "length scaling" trick: q and k are each multiplied by `sqrt(1/t)` via the
  RoPE cos/sin tables (§3.3). The pre-softmax logit multiplier is therefore
  `(0.1 ln s + 1)^2`, not `0.1 ln s + 1` (INFERRED from the definition).
  vLLM at the pin:
  - `yarn_get_mscale(s, m) = 0.1·m·ln(s) + 1` (`vllm/model_executor/layers/rotary_embedding/common.py:70-73`);
  - it is multiplied into cos and sin (`yarn_scaling_rope.py:82-83`).
- **DeepSeek variant**:
  - DSV2 §3.1.4: "YaRN was specifically applied to the decoupled shared key k^R_t"; s = 40,
    α = 1, β = 32, target 160K;
  - it writes "`sqrt(t) = 0.0707 ln s + 1`", using `sqrt(t)` where YaRN writes `sqrt(1/t)`;
  - then 1000 steps at 32K, batch 576.
  - vLLM's DeepSeek path:
    - multiplies the softmax scale by `mscale(s, mscale_all_dim)^2`
      (`vllm/model_executor/models/deepseek_v2.py:563-566`);
    - scales RoPE cos/sin by `mscale(s, mscale)/mscale(s, mscale_all_dim)`
      (`rotary_embedding/deepseek_scaling_rope.py:52-55, 110-111`).
  - INFERRED: 0.0707 ≈ 0.1 × 0.707, consistent with `mscale_all_dim ≈ 0.707` in that formula.
    The HF config values were not checked here.
- **Dynamic scaling with a KV cache**: "cache the kv-embeddings before applying rotary position
  embeddings, as the RoPE of every token changes when s changes" (YaRN §3.4). StreamingLLM has
  the same requirement (§2.2).

---

## 6. DeepSeek Sparse Attention (DSV3.2 §2.1)

- **Lightning indexer** (Eq. 1): `I_{t,s} = Σ_{j=1}^{H^I} w^I_{t,j} · ReLU(q^I_{t,j} · k^I_s)`.
  `q^I, w^I` come from the query token and `k^I_s ∈ R^{d^I}` from each preceding token. ReLU is
  used "for throughput". It has few heads and "can be implemented in FP8".
- **Token selection** (Eq. 2): attention runs over only the KV entries `c_s` whose index score
  is in the top-k for query t.
- **Instantiated on MLA's MQA mode**: each latent is one KV entry shared across query heads
  (§2.1, App. A).
- **Training** (§2.1.1):
  1. Dense warm-up: freeze everything except the indexer. Train it with
     `L^I = Σ_t KL(p_{t,:} ‖ Softmax(I_{t,:}))` (Eq. 3), where `p` is the main attention summed
     over heads and L1-normalised. lr 1e-3, 1000 steps × 16 × 128K = 2.1B tokens.
  2. Sparse stage: KL restricted to the selected set `S_t` (Eq. 4). The indexer input is
     detached, so the indexer learns only from `L^I` and the model only from the LM loss.
     **k = 2048** tokens per query, lr 7.3e-6, 15,000 steps × 480 × 128K = 943.7B tokens.
- **Cost** (§2.3): core attention goes from O(L²) to O(Lk), but "the lightning indexer still has
  a complexity of O(L²)". Short prefills use a masked MHA mode to simulate DSA.
- **Misstatement to avoid: DSA does not shrink stored KV.** Every past `c_s` stays cached, since
  any of them may be selected later, and the indexer keys `k^I_s` are an *additional* per-token
  cache (INFERRED from Eq. 1-2). vLLM at the pin:
  - indexer K cache, `Indexer` at `vllm/model_executor/models/deepseek_v2.py:683-745`: FP8 values
    plus one fp32 scale per 128 elements, `head_dim + head_dim//128*4` bytes. With
    `index_head_dim = 128` that is **132 B/token/layer** (INFERRED arithmetic; code comments give
    `index_n_heads` 64 and head_dim 128 at L702-703);
  - main MLA cache in "FP8 with scale" format: **656 B/token/layer** for V3.2
    (`vllm/v1/attention/backends/mla/flashmla_sparse.py:113-124`). That is 512 FP8 NoPE bytes,
    16 B of four fp32 scales and 128 B of BF16 RoPE (64 values). The same note gives:
    - **584 B** for "DeepSeek V4": 448 FP8 NoPE + 128 B BF16 RoPE + 8 B of ue8m0 scales
      (L125-133);
    - **528 B** for "DeepSeek V4.1": all 512 dims FP8, RoPE included, plus 16 ue8m0 scales, one
      per 32 values, i.e. MXFP8 (L135-139).
  - Per-token total, INFERRED: (656 + 132) × 61 layers = 48,068 B ≈ 46.9 KiB/token, assuming
    V3.2 keeps V3's 61 layers ("exactly the same architecture as DeepSeek-V3.2-Exp", §2.1) and
    every layer has an indexer. vLLM supports configs where only some layers have one
    (`deepseek_v2.py:1084-1095`).

---

## 7. Applicability to MoE coding models (INFERRED)
- KV memory competes with expert residency in fast memory. MLA- or GQA-sized caches (§1.4) set
  how much VRAM remains for experts at a target context.
- Code-repository contexts are long and reference distant identifiers. Eviction methods tuned on
  QA/summarisation (H2O, SnapKV) and sink-plus-window methods (StreamingLLM, which per its own
  limitation keeps no long-term memory) need task-specific validation on code before use.
- KIVI-style asymmetric quantization is architecture-agnostic for MHA/GQA K/V. For MLA, the
  latent `c` is neither a per-head key nor a value. Whether the per-channel/per-token split
  transfers is UNVERIFIED. vLLM's FP8 MLA format keeps the RoPE part in BF16 (§6).
