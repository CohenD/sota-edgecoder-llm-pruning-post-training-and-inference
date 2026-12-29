# Structured pruning: width, depth, heads, and prune-then-distill

**Scope:** removing whole structures (channels, heads, embedding dimensions, layers) from dense
transformer LLMs. Covers:
- LLM-Pruner (dependency groups plus Taylor importance);
- SliceGPT (rotate then delete embedding dimensions);
- ShortGPT and angular-distance layer removal;
- Minitron (activation-importance width/depth pruning plus distillation);
- attention-head pruning (Michel et al.).

Expert-level structure is in `moe_expert_pruning_and_merging.md`.

**Sources verified on 2026-12-16.**

| Key | Source | Pin |
|---|---|---|
| LLM-Pruner | Ma, Fang, Wang, arXiv 2305.11627 (v3) | code `horseee/LLM-Pruner` @ `128a07d977f9b205d60ab14cfbc6a78f8a8e39d2` |
| SliceGPT | Ashkboos et al., arXiv 2401.15024 (v2) | code `microsoft/TransformerCompression` @ `183cd92d8469bf3f1e979585a08dc382692bfbed` |
| ShortGPT | Men et al., arXiv 2403.03853 (v3) | no official code inspected |
| Deeper | Gromov et al., "The Unreasonable Ineffectiveness of the Deeper Layers", arXiv 2403.17887 (v2) | no code inspected |
| Minitron | Muralidharan et al., "Compact Language Models via Pruning and Knowledge Distillation", arXiv 2407.14679 | NVlabs/Minitron not inspected |
| Minitron-2 | Sreenivas et al., "LLM Pruning and Distillation in Practice: The Minitron Approach", arXiv 2408.11796 | — |
| Heads | Michel, Levy, Neubig, "Are Sixteen Heads Really Better than One?", arXiv 1905.10650 | — |

None of these six papers reports MoE experiments: no match for "mixture-of-experts", "MoE" or
"Mixtral" in their text.

---

## 1. LLM-Pruner (arXiv 2305.11627)

### Method (§3)
- **Dependency graph.** Neuron `N_j` depends on `N_i` if it is the only input or output of the
  other (Eqs. 1–2).
  - Starting from any trigger neuron, the coupled structures form a **group** that must be
    pruned together, e.g. the q/k/v/o slices of one head, or an MLP channel across
    gate/up/down (§3.1, Fig. 2).
- **Vector-wise importance** (Eq. 3): `I_{W_i} = |ΔL| = |∂Lᵀ/∂W_i · W_i − ½ W_iᵀ H W_i + O(‖W_i‖³)|`.
  - The first-order term is kept because the calibration data are not the training data, so the
    gradient is not about zero (§3.2).
- **Element-wise importance** (Eqs. 4–5). The diagonal Hessian is approximated by the Fisher
  term `½ Σ_j (∂L(D_j)/∂W_i^k · W_i^k)²`.
- **Group aggregation** (§3.2): Summation, Production, Max, or Last-Only.
- **Recovery** (§3.3): LoRA on the pruned model (Eq. 6).

### Defaults in the paper
- **Pruning calibration:** 10 random BookCorpus samples, each truncated to 128 tokens (§4,
  "Implementation Details").
- **Recovery:** cleaned Alpaca (~50k samples), 2 epochs, about 3 h on one GPU.

### Reference implementation
- **Importance choices:** `hf_prune.py:L70-L89` (`random | l1 | l2 | taylor`).
- **Root instances:** `hf_prune.py:L111-L112`. `q_proj` and `gate_proj` of layers
  `[block_*_layer_start, block_*_layer_end)`.
- **Gradient pass:** `hf_prune.py:L127-L138`. BookCorpus examples are drawn with
  **`seq_len = 64`** (L128). Second-order terms accumulate `grad²/num_examples` (L138).
- **Taylor salience:** `LLMPruner/pruner/hf_llama_pruner.py:L241-L275`.
  - `W·∇W` is first order; `W·acc_grad·W` is second order.
  - `param_mix` combines them with a ½ factor (L262-L273).
  - Absolute values are taken when reducing (L276-L305).
- **CLI defaults:** `hf_prune.py:L277-L300`.
  - `pruning_ratio=0.5`, `pruner_type='l2'`, `taylor='param_first'`, `grouping_strategy='sum'`,
    `num_examples=10`.
  - Layers 3–31 for both attention and MLP.

### Common misstatements
- **"`--pruning_ratio 0.25` removes 25% of parameters."** The README's LLaMA recipe passes 0.25
  with layers 4–30 only and labels the result "~20% parameters pruned" (`README.md:L120-L130`).
  - The ratio applies to channels inside the pruned layers, not to the whole model.
- **"The default Taylor variant is param_mix."**
  - `README.md:L135` says so, but the code default is `param_first` (`hf_prune.py:L299`).
  - The paper's calibration length is 128 tokens; the code uses 64 (`hf_prune.py:L128`).
- **Routed-expert applicability (INFERRED).** The dependency-group idea maps to per-expert
  intermediate channels (gate/up rows and down columns of one expert).
  - Gradients through rarely routed experts are sparse, so Taylor scores for cold experts rest on
    few tokens.

---

## 2. SliceGPT (arXiv 2401.15024)

### Method (§3)
- **Computational invariance.** For orthogonal `Q`, `RMSNorm(XQ)Qᵀ = RMSNorm(X)` (Eq. 2).
  - Rotating each block's output and counter-rotating the next block's input leaves the network
    unchanged (§3.2).
  - LayerNorm networks are first converted to RMSNorm by absorbing the mean subtraction and
    scale into adjacent linears (§3.2, Eq. 1).
- **Choosing `Q_ℓ` by PCA.** `C_ℓ = Σ_i X_{ℓ,i}ᵀ X_{ℓ,i}` over calibration sequences, where
  `X_{ℓ,i}` is the RMSNorm output (Eq. 8). `Q_ℓ` holds its eigenvectors sorted by eigenvalue.
  - The inputs of later layers are taken from the already transformed network (§3.3).
- **Slicing.** `Z = XQD` with deletion matrix `D ∈ R^{D×D_small}` (Eq. 9). Delete rows of
  `W_in`, columns of `W_out` and `W_embd` (§3.4).
- **Residual overhead.** Different `Q` per block require inserting `Q_{ℓ−1}ᵀ Q_ℓ` (sliced to
  `D_small × D_small`) into each residual connection.
  - These "cannot be pre-computed and add a small (D×D) overhead" (§3.3, Fig. 4).

### Defaults in the paper
- **Calibration:** WikiText-2 train or Alpaca (§4). Table 1 uses 1024 samples × 2048 tokens.
- **Per-layer variable slicing:** the appendix variant sets a variance fraction instead of a
  fixed level, with calibration size 128 at maximum sequence length (Appendix, Table 6).

### Reference implementation
- **PCA:** `src/slicegpt/rotate.py:L502-L530` (`pca_calc`).
  - Adds a damping of 1% of the mean diagonal (L520-L522).
  - `torch.linalg.eigh` (L523), descending sort (L525).
- **Rotate and slice:** `src/slicegpt/rotate.py:L18-L122` per weight type. Drivers
  `rotate_and_slice_sequential` L141 and `rotate_and_slice_parallel` L255.
- **CLI defaults:** `experiments/run_slicegpt.py:L45-L58`. Calibration `wikitext2`,
  `--cal-nsamples 128`, `--cal-max-seqlen 2048`, seed 42.

### Common misstatements
- **"Slicing 25% removes 25% of parameters."**
  - The paper's Phi-2 at 25% slicing "has approximately 2.2B parameters" against 2.8B dense
    (§4).
  - That is about 21% fewer (INFERRED: 2.2/2.8 = 0.786), because the residual `Q` matrices are
    added and not every matrix is sliced on both sides.
- **"SliceGPT is calibration-free like rotation methods."** No. `Q` comes from PCA on
  calibration activations (Eq. 8). The code default (128 samples) differs from the paper's Table 1
  setting (1024).

**Routed-expert applicability (INFERRED).**
- The router is a linear map from the RMSNorm output, so it rotates like any `W_in`, and routing
  decisions are unchanged before slicing.
- After slicing, router logits are computed in the reduced basis, so top-k decisions can change.
- Expert intermediate widths are untouched. Slicing shrinks only the `d_model`-side dimension
  of every expert matrix.

---

## 3. Layer removal: ShortGPT and angular distance

### ShortGPT (arXiv 2403.03853)
- **Block Influence** (Eq. 1): `BI_i = 1 − E_{X,t} [ X_{i,t}ᵀ X_{i+1,t} / (‖X_{i,t}‖₂ ‖X_{i+1,t}‖₂) ]`.
  - It is the mean over tokens `t` of 1 − cosine(input, output) of layer `i`.
- **Removal** (§3.2): sort layers by BI ascending and delete the lowest. The chosen layers need
  not be contiguous.
- **Calibration and evaluation:** PG19 is used to compute layer importance and perplexity
  (§4.1).
- **Claim** (§1 contributions): about 90% of performance is kept while removing about 25% of
  parameters.

### Angular-distance block removal (arXiv 2403.17887)
- **Algorithm** (§3.2):
  1. Choose `n`.
  2. Compute `d(x^{(ℓ)}, x^{(ℓ+n)})` (Eq. 7).
  3. Take `ℓ* = argmin_ℓ d` (Eq. 6).
  4. Drop layers `ℓ*…ℓ*+n−1`.
  5. Optionally heal with a small amount of fine-tuning (QLoRA in the paper).
- **Distance** (Eq. 7): `d = (1/π) arccos( x_T^{(ℓ)} · x_T^{(ℓ+n)} / (‖x_T^{(ℓ)}‖ ‖x_T^{(ℓ+n)}‖) )`.
  It uses the **final token `T`** of the sequence only.
- **Simpler heuristic** (§1). Remove layers from the **penultimate** layer towards shallower ones,
  then heal. After healing it "nearly matches" the similarity-informed method.
- **Caveat** (§1). QA benchmarks (MMLU, BoolQ) are robust to heavy layer removal, but C4
  validation loss degrades smoothly with the fraction removed.

### Common misstatements
- **"BI and angular distance are the same metric."** No.
  - BI is a single-layer, token-averaged `1 − cos` used to drop individual layers (ShortGPT Eq. 1).
  - The angular distance compares `x^{(ℓ)}` and `x^{(ℓ+n)}` across an `n`-layer block, at the last
    token only, and drops one contiguous block (2403.17887 Eqs. 6–7).
- **"Layer pruning is free."** 2403.17887 §1 reports smooth next-token-loss damage even when QA
  accuracy holds. Minitron-2 (§4.2 below) finds PPL-based layer importance a poor predictor of
  downstream accuracy.

**Routed-expert applicability (INFERRED).**
- Dropping an MoE layer removes all of its experts and its router at once: a coarse but
  runtime-trivial memory cut.
- Layers with special roles must be checked against the model's config before ranking. Examples
  are dense first layers, or layers hosting auxiliary modules (for DeepSeek-V4.1 see
  `docs/kb/deepseek-v41/arch_layer_by_layer.md`).

---

## 4. Minitron: width/depth pruning plus distillation

### 4.1 Compact LMs via Pruning and KD (arXiv 2407.14679)
- **Activation-based importance** from a 1024-sample calibration set, forward only (§2.2):
  - head: `F_head^{(i)} = Σ_{B,S} ‖Attn(XW^{Q,i}, XW^{K,i}, XW^{V,i})‖₂`
  - neuron: `F_neuron^{(i)} = Σ_{B,S} X (W_1^i)ᵀ`
  - embedding channel: `F_emb^{(i)} = Σ_{B,S} LN(X)_i`
  - Batch and sequence aggregations are searched among mean(abs), L2 and variance. The chosen
    setting is `(batch = L2, seq = mean)` (best practice 2).
- **Depth importance.** Either PPL after removing one layer, or ShortGPT's BI (§2.2).
- **Head pruning with residual add-back** (§2.3). When pruning to `K` of `L` heads, new head
  `i = head_i + (head_i − head_{2K−i+1})`, applied to query heads only.
- **Distillation** (§3).
  - `L_logits = (1/l) Σ_k Loss(p_t^k(x,τ), p_s^k(x,τ))`.
  - `L_is = (1/l) Σ_{k∈H} Σ_i Loss_k(h_t^{ki}, h_s^{ki})`, on post-LayerNorm hidden states, with a
    learned linear up-projection of the student states.
  - `L = L_CLM + L_logits + α·L_is`, where `α = L_logits/L_is` is computed dynamically.
- **The "structured compression best practices" list** (§4.1). Selected:
  - (2) the importance aggregation above;
  - (3) single-shot importance, since iterative gives no benefit;
  - (4) prefer width over depth at ≤15B;
  - (5) retrain with KLD distillation only;
  - (6) logit + intermediate + embedding distillation when depth is cut a lot, (7) logit-only
    otherwise;
  - (8) prune from the model closest to the target size.

### 4.2 The Minitron Approach in practice (arXiv 2408.11796)
- **Teacher correction** (abstract, §2). Lightly fine-tune the *teacher* on the distillation
  data, used when the original pre-training data are unavailable. Without it, distillation from
  a different dataset gives "sub-optimal guidance".
- **Targets.** Mistral NeMo 12B → 8B and Llama 3.1 8B → 4B, with width and depth variants
  (abstract).
- **Distillation budget.** The distillation token count reported in the training table is 94B
  (table "Training Tokens").
- **Depth pruning on Llama 3.1 8B** (§4, Figs. 8–9).
  - Rank layer blocks by Winogrande accuracy after removal, not by LM loss.
  - Dropping 16 layers chosen by per-layer importance gives random Winogrande (0.5). Removing
    contiguous layers 16–31 does much better.
  - The paper's stated observation: "dropping contiguous layers is better than individual, as also
    observed in Gromov et al." (§ "Depth Pruning Metrics"; the section number was not
    verified).

### Common misstatements
- **"Minitron uses gradient importance."** No. Importance is activation-based and forward-only by
  design (§2.2).
- **"Depth and width are interchangeable."** The paper's best practice is width over depth at
  ≤15B (practice 4). Minitron-2 shows LM-loss layer ranking misleads for depth.

**Routed-expert applicability (INFERRED).**
- The neuron score generalises to per-expert intermediate channels (rows of `W_1` per expert),
  aggregated over routed tokens only.
- The embedding-channel score applies to the shared `d_model`, which every expert and the router
  read. Embedding-width pruning therefore changes all experts at once.

---

## 5. Attention-head pruning (Michel et al., arXiv 1905.10650)

- **Mask formulation.** Heads are multiplied by mask variables `ξ_h ∈ {0,1}` (§2.3, Eq. 1).
- **Importance** (§4.1, Eq. 2): `I_h = E_x |∂L(x)/∂ξ_h| = E_x |Att_h(x)ᵀ ∂L(x)/∂Att_h(x)|`.
  - The absolute value is "crucial" so that positive and negative contributions do not cancel.
  - It is equivalent to the Taylor criterion of Molchanov et al. 2017.
- **Normalisation.** Importances are ℓ2-normalised per layer (§4.1, following Molchanov et al.).
- **Procedure.** Sort all heads globally and remove them iteratively, avoiding combinatorial
  search (§4).
- **Findings.**
  - Many heads can be removed at test time. Some layers reduce to a single head (abstract).
  - Encoder–decoder attention is far less prunable: replacing the last enc–dec layer of WMT with
    one head costs at least 13.5 BLEU (§3.3, Table 2).
- **Misstatement.** "Head pruning is a 2019 BERT-only result." The criterion is the same Taylor
  form that Minitron replaces with an activation norm for LLMs (§4 above). Michel et al. evaluate
  WMT and BERT-type models only.
- **Routed-expert applicability (INFERRED).** Attention is shared, not routed, so head pruning is
  orthogonal to expert pruning.
  - For MLA or compressed-KV attention, heads share latent projections, so per-head removal must
    respect that coupling (dependency groups as in §1).
