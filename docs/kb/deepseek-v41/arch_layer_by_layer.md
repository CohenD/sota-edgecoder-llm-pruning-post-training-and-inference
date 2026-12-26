# DeepSeek-V4.1-Flash-1214: forward pass, layer by layer

Sources: Hugging Face `deepseek-ai/DeepSeek-V4.1-Flash-1214` at revision
`1589ebaad349c28fa53ee02584ff0b48c1728522` (MIT). Every claim cites one of these:
- `inference/<file>.py:Lx-Ly`: line numbers in the pinned file.
- `config.json:<key>`: the HF config. Text keys sit under `text_config`.
- `inference/config.json:<key>`: the runtime config read by `ModelArgs`.
- `tensors.json:<name>`: the shape/dtype listing of the 48 safetensors shards.

Anything marked **INFERRED** is reasoning, not something read from a source.

Notation:
- B = batch, S = tokens in the current forward chunk, T = tokens so far.
- d = 5120 (`config.json:hidden_size`), n_hc = 4 (`config.json:hc_mult`).

Runtime scope:
- The reference runtime supports a prefill at `start_pos == 0` (S ≥ 1) and decode steps of exactly one
  token (S = 1). The decode branches index `kv.squeeze(1)` into one ring slot
  (`inference/model.py:L718-L720`, `inference/model.py:L476-L480`).
- **INFERRED**: there is no chunked prefill and no multi-token decode, which speculative verification
  would need.

---

## 0. Top-level shape of the computation

`Transformer.forward` (`inference/model.py:L1244-L1275`):

```python
engram_hashes = self.engram_hash(input_ids, start_pos, engram_mask)        # L1255  token-id-only
h = self.embed(input_ids)                                                  # L1256  [B,S,5120] bf16
if images is not None: self.merge_image_embeddings(images, h)              # L1257-L1259
h = h.unsqueeze(2).repeat(1, 1, self.hc_mult, 1)                           # L1261  [B,S,4,5120]
pre_mix = make_identity_pre_mix(h, self.hc_mult)                           # L1263  one-hot on copy 0
for i, layer in enumerate(self.layers):                                    # 40 blocks
    if layer.engram is not None:                                           # layers 1, 14
        h = layer.engram(h, engram_hashes[:, :, layer.engram.layer_hash_index, :], engram_mask)  # L1265-L1266
    if i in self.target_layer_ids:                                         # 37, 38, 39
        main_hiddens.append(h.mean(dim=2))                                 # L1268-L1269 (for DSpark)
    h, pre_mix = layer(h, start_pos, pre_mix, image_mask)                  # L1270
h = layer.hc_pre(h, pre_mix)                                               # L1271  collapse 4 -> 1
logits = self.head(self.norm(h))                                           # L1272  last position only, fp32
output_ids = sample(logits, self.temperature)                              # L1273  Gumbel-max
```

The class docstring summarises it as "embed -> expand to hc_mult copies -> blocks -> collapse -> logits"
(`inference/model.py:L1187`). Every attention is causal, there is no cross-attention, and
`config.json:architectures` = `DeepseekV41ForCausalLM`. The tech report nevertheless calls the
40-layer stack a **Causal Encoder-Decoder (CED)**: layers 0–19 are the causal encoder and layers
20–39 the decoder, whose global (compressed) KV is computed once, at layer 20, from the final
encoder hidden state (tech report p.7 L292-L293, p.9 L379-L413). In the code this is the
`kv_source_layer_ids` split described in §3.4 and §8; see also `text_only_and_removal.md` §3. The
DSpark/MTP stages (`self.mtp`) are **not** called by `forward`. They run
only in `forward_spec` (`inference/model.py:L1277-L1285`). See `dspark_mtp.md`.

---

## 1. Embedding

- `ParallelEmbedding(vocab_size=129280, dim=5120)` (`inference/model.py:L1204`). It is sharded by vocab
  rows across tensor-parallel ranks, and off-rank ids are zeroed before an `all_reduce`
  (`inference/model.py:L152-L178`).
- Weight: `tensors.json:embed.weight` BF16 [129280, 5120] (1,323,827,200 B).
- Untied from the head: `config.json:tie_word_embeddings` = false, and there is a separate
  `tensors.json:head.weight`.
- Output h ∈ R^{B×S×5120} in BF16. Under `generate.py`, the default dtype is bf16
  (`inference/generate.py:L120`).
- Image spans, when present, overwrite rows of h with ViT/aligner features and learned delimiter
  vectors (`inference/model.py:L1231-L1242`). See `text_only_and_removal.md`.

## 2. Hyper-connections (hc_mult = 4)

### 2.1 Where the streams are expanded and collapsed
- **Expand:** right after the embedding, h is replicated into 4 identical copies,
  X ∈ R^{B×S×4×5120} (`inference/model.py:L1260-L1261`).
- The initial `pre_mix` is one-hot on copy 0 (`inference/model.py:L1162-L1166`).
- **Inside each block:** each sublayer (attention, then MoE) reads a *collapsed* input
  (`hc_pre`) and writes back an *expanded* output (`hc_post`) (`inference/model.py:L983-L996`).
- **Final collapse:** `layer.hc_pre(h, pre_mix)` with the last block's `ffn_pre`
  (`inference/model.py:L1271`). Then the final RMSNorm and the head run.
- **Engram** adds to all 4 copies directly, before the block, outside `hc_pre`/`hc_post`
  (`inference/model.py:L1265-L1266`, `inference/model.py:L365`).
- **DSpark capture:** reads the plain mean over the 4 copies (`h.mean(dim=2)`,
  `inference/model.py:L1269`).

### 2.2 Parameters (per block, attention and FFN each have one set)
`mix_hc = (2 + hc_mult) * hc_mult = 24`, `hc_dim = hc_mult * dim = 20480`
(`inference/model.py:L940-L948`). The parameters are fp32:

| tensor | shape | dtype | source |
|---|---|---|---|
| `layers.L.hc_attn_fn`, `layers.L.hc_ffn_fn` | [24, 20480] | F32 | `tensors.json:layers.0.hc_attn_fn` |
| `layers.L.hc_attn_base`, `layers.L.hc_ffn_base` | [24] | F32 | `tensors.json:layers.0.hc_attn_base` |
| `layers.L.hc_attn_scale`, `layers.L.hc_ffn_scale` | [3] | F32 | `tensors.json:layers.0.hc_attn_scale` |

### 2.3 Coefficient computation (`hc_mixes` + `hc_split_sinkhorn`)
`inference/model.py:L950-L957` and `inference/kernel.py:L406-L474`. Per token, with x = flatten(X) ∈ R^{20480}
in fp32:

```
r      = 1 / sqrt( mean_i x_i^2 + 1e-20 )            # one statistic over all 4×5120 values (L954-L955; norm_eps = config.json:rms_norm_eps)
m      = (W_fn · x) * r                               # m ∈ R^24, W_fn = hc_*_fn [24, 20480]  (L956)
pre_j  = sigmoid(s0 · m_j      + b_j)      + 1e-6     # j = 0..3      (kernel.py:L426-L427; eps = config.json:hc_eps)
post_j = 2 · sigmoid(s1 · m_{4+j} + b_{4+j})          # j = 0..3      (kernel.py:L428-L429)
C_jk   = s2 · m_{8+4j+k} + b_{8+4j+k}                 # 4×4, row-major (kernel.py:L430-L431)
C      = softmax_k(C) + 1e-6                          # row softmax   (kernel.py:L436-L443)
C      = C / (Σ_j C_jk + 1e-6)                        # column norm   (kernel.py:L445-L448)
repeat hc_sinkhorn_iters - 1 = 19 times:              # (kernel.py:L450-L458; config.json:hc_sinkhorn_iters = 20)
    C = C / (Σ_k C_jk + 1e-6)                         # row norm
    C = C / (Σ_j C_jk + 1e-6)                         # column norm
```
Here (s0, s1, s2) = `hc_*_scale` and b = `hc_*_base`. The last operation is a column normalisation,
so Σ_j C_jk ≈ 1 holds exactly up to eps, and the rows are approximately normalised. The docstring
describes this as `comb` being "made doubly stochastic by Sinkhorn" (`inference/model.py:L914`).

The `pre` weights are **not** normalised to sum to 1: each lies in (1e-6, 1+1e-6). The `post` weights
lie in (0, 2).

### 2.4 Collapse and expand
- `hc_pre`: u = Σ_j pre_j · X_j, computed in fp32 and cast back to bf16 (`inference/model.py:L959-L962`).
- `hc_post`: X'_k = post_k · y + Σ_j C_jk · X_j, cast to bf16 (`inference/model.py:L964-L968`). In
  matrix form, X' = Cᵀ X + post ⊗ y.
- **INFERRED**: because C is close to doubly stochastic, the copy-mean evolves as
  mean_k X'_k ≈ mean_j X_j + mean(post) · y.

### 2.5 The one-sublayer lag in `pre`
Each sublayer's `hc_mixes` produces the `pre` weights for the *next* sublayer
(`inference/model.py:L916`, `inference/model.py:L978-L981`). Written out
(`inference/model.py:L983-L996`):

```
(a_pre, a_post, a_C) = mixes_attn(X)          # from the block input
u = attn_norm( Σ_j p_j X_j )                  # p = pre_mix handed in (previous block's f_pre; e_0 for block 0)
Y = Cᵀ_a X + a_post ⊗ Attn(u)
(f_pre, f_post, f_C) = mixes_ffn(Y)
v = ffn_norm( Σ_j a_pre_j Y_j )               # attention-time a_pre collapses the post-attention stream
X_next = Cᵀ_f Y + f_post ⊗ MoE(v)
return X_next, f_pre                          # f_pre collapses the next block's attention input
```
- Block 0's attention input is u = attn_norm(X_0) = attn_norm(embedding), since the 4 copies are
  identical and the mix is one-hot.
- The final collapse uses block 39's `f_pre` (`inference/model.py:L1271`).
- The tech report explains the lag as **Single-Pass mHC**: input-mixing coefficients are shifted by
  one block so that the residual update, input mixing and coefficient prediction fuse into one kernel
  (Mega-mHC) with (2n+2)d activation traffic. The report states that "this shift incurs negligible
  performance degradation", and that pre-training kept the multi-kernel implementation (tech report
  pp.12-13 L584-L636). Whether pre-training itself applied the shifted schedule is not stated
  unambiguously (see `open_questions.md` A.3).

Cost per block (**INFERRED** arithmetic): 2 × 24 × 20480 = 983,040 MACs, plus 2 × 1,966,080 B = 3,932,160 B of
fp32 `hc_*_fn` weights read per token at batch 1.

## 3. Attention block

### 3.1 Projections (all layers, including MTP)
Constructed in `inference/model.py:L623-L699`. Shapes for layer 0 come from `tensors.json` (all
40 layers are identical here).

| op | math | weight (stored) | source |
|---|---|---|---|
| query down | q_r = RMSNorm_{1280}(W_qa x) | `layers.0.attn.wq_a.weight` F8_E4M3 [1280, 5120] + `.scale` F8_E8M0 [40, 160] | `inference/model.py:L641-L642`, `inference/model.py:L771` |
| query up | q = W_qb q_r → [64 heads, 512] | `layers.0.attn.wq_b.weight` F8_E4M3 [32768, 1280] + `.scale` [1024, 40] | `inference/model.py:L643`, `inference/model.py:L772` |
| KV (single head) | kv = RMSNorm_{512}(W_kv x) ∈ R^512 | `layers.0.attn.wkv.weight` F8_E4M3 [512, 5120] + `.scale` [16, 160] | `inference/model.py:L644-L645`, `inference/model.py:L706` |
| output A (grouped) | z_g = W_oa^{(g)} o_g, g = 0..7, o_g ∈ R^{4096}, z_g ∈ R^{1024} | `layers.0.attn.wo_a.weight` F8_E4M3 [8192, 4096] + `.scale` [256, 128]; **BF16 after convert** | `inference/model.py:L646-L650`, `inference/model.py:L786-L789`, `inference/convert.py:L157-L173` |
| output B | out = W_ob [z_0..z_7] ∈ R^{5120} | `layers.0.attn.wo_b.weight` F8_E4M3 [5120, 8192] + `.scale` [160, 256] | `inference/model.py:L651`, `inference/model.py:L790` |
| sink | per-head extra logit | `layers.0.attn.attn_sink` F32 [64] | `inference/model.py:L640` |
| norms | q_norm [1280], kv_norm [512] | BF16 | `tensors.json:layers.0.attn.q_norm.weight`, `tensors.json:layers.0.attn.kv_norm.weight` |

The config values behind these shapes:
- `config.json:num_attention_heads` = 64
- `config.json:head_dim` = 512
- `config.json:num_key_value_heads` = 1
- `config.json:q_lora_rank` = 1280
- `config.json:o_groups` = 8
- `config.json:o_lora_rank` = 1024
- `config.json:qk_rope_head_dim` = 64

nope_head_dim = 512 − 64 = 448 (`inference/model.py:L633`).

**K = V.** A single 512-d vector per position serves as both key and value. In `sparse_attn`, the same
gathered `kv_shared` tile feeds QKᵀ (`inference/kernel.py:L365`) and PV (`inference/kernel.py:L380`).
This is MQA with one shared latent.
- **INFERRED**: this resembles absorbed MLA, where the value up-projection is folded into the grouped
  `wo_a`.

### 3.2 RoPE variant and dims
- RoPE rotates the last `rope_head_dim = 64` dims of each 512-d query head, of the window KV, and of the
  compressed latents, plus the last 64 of the 128 indexer dims (`inference/model.py:L773`,
  `inference/model.py:L707`, `inference/model.py:L759`, `inference/model.py:L545`,
  `inference/model.py:L552`).
- Adjacent element pairs are treated as complex numbers (interleaved convention)
  (`inference/model.py:L392-L406`).
- Two frequency tables exist, selected per layer by `compress_ratio` (`inference/model.py:L681-L699`):
  - `compress_ratio > 0` (layers 2–39): θ = `config.json:compress_rope_theta` = 160000, with YaRN
    (`original_seq_len` 65536, factor 16, β_fast 32, β_slow 1;
    `config.json:rope_scaling`). This table is used for that layer's queries and window KV as well,
    not only for its compressed KV.
  - `compress_ratio == 0` (layers 0, 1 and MTP 40–42): θ = `config.json:rope_theta` = 10000,
    with YaRN disabled.
- YaRN math (`inference/model.py:L376-L386`), with dim = 64 and i = 0..31:
  - f_i = θ^{−2i/64}
  - low = ⌊cd(32)⌋, high = ⌈cd(1)⌉, where cd(r) = 64 · ln(65536 / (2πr)) / (2 ln θ)
  - ramp_i = clip((i − low)/(high − low), 0, 1)
  - f'_i = f_i · (1 − ramp_i) + (f_i / 16) · ramp_i
- **INFERRED** (computed): for θ = 160000, cd(32) = 15.45 and cd(1) = 24.71, so
  low = 15 and high = 25.
  - Frequency pairs 0–15 are unchanged (wavelength ≤ 1,728 tokens).
  - Pairs 25–31 are divided by 16.
  - Pairs 16–24 are blended.
- **No YaRN attention-temperature (mscale) term exists.** The softmax scale is exactly
  `head_dim**-0.5` = 512^{−1/2} (`inference/model.py:L652`). There is no `mscale` anywhere in
  `inference/model.py` (grep).
- **Inverse rotation of the output.** After attention, the last 64 dims of each head's output are
  rotated by the *conjugate* of the query's rotation (`inference/model.py:L782`; docstring
  `inference/model.py:L393-L395`).
  - **INFERRED**: values carry their key's position rotation, because V = K. Un-rotating by the query
    position leaves a relative rotation.
- Positions of compressed entries: group j is placed at position j · ratio, its first token
  (`inference/model.py:L753-L758`, `inference/model.py:L538-L543`).

### 3.3 Sliding window (every layer)
- Window size: `config.json:sliding_window` = 128 (`inference/model.py:L636`).
- The ring buffer `window_kv_cache` [B, 128, 512] is allocated in the default dtype
  (`inference/model.py:L664-L669`).
- kv is RoPE'd, then quantised and dequantised in place to FP8 E4M3 with a power-of-two E8M0 scale per
  32 elements, RoPE tail included (`inference/model.py:L701-L708`).
- Prefill: the full chunk is attended under a causal 128-window mask, and the ring is seeded with the
  last 128 positions (`inference/model.py:L709-L717`, `inference/model.py:L417-L420`).
- Decode: write slot `start_pos % 128` and attend to the whole ring. Slots not yet filled are −1
  (`inference/model.py:L718-L721`, `inference/model.py:L421-L424`).
- The window includes the current token.

### 3.4 Compressed sparse attention (layers with compress_ratio > 0)
From `config.json:compress_ratios` (43 entries, MTP included; verified with a script):

| ratio | layer ids |
|---|---|
| 0 | 0, 1, 40, 41, 42 |
| 2 | 2–19 |
| 1 | 20–39 |

Roles:
- **KV sources** (`config.json:kv_source_layer_ids` = [2, 8, 14, 20]) own a `Compressor` and a
  compressed cache (`inference/model.py:L654-L660`, `inference/model.py:L670-L680`).
- Every other layer with ratio > 0 reads the cache of the most recent source, through
  `shared_attn.compress_kv` (`inference/model.py:L747-L749`, `inference/model.py:L764`,
  `inference/model.py:L1169-L1183`).
- **Index sources** (`config.json:index_source_layer_ids` = [2, 8, 14, 20, 24, 28, 32, 36]) own an
  `Indexer` (`inference/model.py:L656`, `inference/model.py:L661-L662`).
- Other layers reuse `shared_attn.topk_idxs` from the most recent index source
  (`inference/model.py:L726-L727`).
- Index *keys* exist only in KV-source layers (`owns_k`, `inference/model.py:L500`,
  `inference/model.py:L517-L525`).
- Layers 24/28/32/36 score with their own queries against layer 20's index keys
  (`inference/model.py:L548-L555`).
- **Candidate source:** layer 20 (`config.json:candidate_source_layer_id`) selects
  `candidate_topk_blocks` = 2048 blocks of `candidate_block_size` = 8 positions
  (`inference/model.py:L570-L573`, `inference/model.py:L584-L611`). Index layers after 20 (24, 28, 32, 36)
  mask their scores to those blocks (`inference/model.py:L503`, `inference/model.py:L574-L576`).

**Mapping to the tech report's terms (CED + CSA2).**
- The report's §4.2.1 model setup gives exactly this layout (tech report pp.21-22 L1093-L1104):
  - Layers 0–1: SWA only.
  - The other 18 encoder layers (2–19): CSA2 with compression 2, in 3 groups of 6. The first layer of
    each group is in **Full** mode, the other 5 in **Reuse** mode.
  - The 20 decoder layers (20–39): compression 1, in 5 groups of 4. Group 1 starts with a Full-mode
    layer, the other groups with a **Reindex**-mode layer. All other decoder layers are Reuse.
- Full = KV source + index source (2, 8, 14, 20). Reindex = index source that reads a preceding
  layer's main KV and indexer K (24, 28, 32, 36). Reuse = neither (report's mode definitions: tech
  report pp.10-11 L491-L546). The config keys encode the same split
  (`config.json:kv_source_layer_ids`, `config.json:index_source_layer_ids`).
- **CED in the code.** Layer 20, the decoder's only Full-mode layer, is the single long-range KV and
  index-key producer for layers 20–39. Its compressor (ratio 1) projects layer 20's own attention input
  `attn_norm(hc_pre(h))`, i.e. the residual stream after layer 19, the last encoder layer
  (`inference/model.py:L461-L462`, `inference/model.py:L740-L764`, `inference/model.py:L985-L987`).
  The report states the same: "the decoder layer assigned to Full Mode computes its own global KV from
  the hidden state of the (L/2)-th layer, i.e. the last layer of the causal encoder" (tech report
  p.11 L544-L546).
- The report's general CED equation gives every decoder layer its own projection W_l^KV of that hidden
  state (tech report p.9 L389-L396). With CSA2, only the Full-mode layer computes it and the others
  reuse its cache, which is what the released checkpoint holds: `attn.compressor.*` tensors exist only
  in layers 2, 8, 14 and 20 (`tensors.json`, §9.2).
- Every layer, decoder included, still computes its own sliding-window KV from its own hidden state
  (`inference/model.py:L701-L721`; tech report p.9 L400-L402).

**Compressor** (`inference/model.py:L429-L485`). For a source layer with ratio r:
- r = 2 (layers 2, 8, 14), weights fp32 in memory, stored BF16 (`inference/model.py:L444-L448`;
  `tensors.json:layers.2.attn.compressor.wkv.weight` BF16 [512, 5120],
  `tensors.json:layers.2.attn.compressor.wgate.weight` BF16 [512, 5120]):
  ```
  c_t = W_ckv x_t,  g_t = W_cg x_t                           # [512] each, fp32 (L464-L465)
  latent_j = RMSNorm_512( Σ_{t in group j} softmax_t(g_t) ⊙ c_t )   # per-channel softmax over the r tokens (L473-L475, L482, L485)
  ```
  A partial trailing group waits in `kv_state` / `score_state` (fp32 [B, r, 512]) until it completes
  (`inference/model.py:L449-L456`, `inference/model.py:L466-L484`).
- r = 1 (layer 20): latent_t = RMSNorm_512(W_ckv x_t) in bf16, with no gate
  (`inference/model.py:L461-L462`; `tensors.json:layers.20.attn.compressor.wkv.weight` BF16 [512, 5120],
  and no `wgate` tensor).
- The compressor's RMSNorm is `tensors.json:layers.2.attn.compressor.norm.weight` BF16 [512].
- After the indexer has consumed the latent, attention RoPEs it at position j · r, quantises and
  dequantises it to **FP4 E2M1 with an E4M3 scale per 16 elements**, and writes it to
  `compress_kv_cache` (`inference/model.py:L750-L762`).

**Indexer** (`inference/model.py:L488-L581`):
- Config: `config.json:index_n_heads` = 32, `config.json:index_head_dim` = 128,
  `config.json:index_topk` = 512.

```
# keys (KV-source layers only), when a group completes:
k_j = RMSNorm_128( W_ik latent_j )           # W_ik: layers.L.attn.indexer.wk.weight BF16 [128, 512]   (L544)
RoPE(k_j[64:128], pos = j·r);  FP4 qdq (E8M0 per 32)   -> k_cache [B, T/r, 128]                     (L545-L547)
# queries (every index-source layer):
q^I = W_iqb q_r  -> [32, 128]                # W_iqb: layers.L.attn.indexer.wq_b.weight F8_E4M3 [4096, 1280]  (L551)
RoPE(q^I[:, 64:128], pos);  FP4 qdq                                                                  (L552-L553)
w = W_wp x * (128^-1/2 · 32^-1/2)            # W_wp: layers.L.attn.indexer.weights_proj.weight BF16 [32, 5120] (L556)
score_t = Σ_h w_h · ReLU( q^I_h · k_t )      # over all t < T/r visible to the query                 (L557-L558)
```
The query reuses the attention's own low-rank `q_r` (`inference/model.py:L736`,
`inference/model.py:L771`), and x is the attn_norm'd block input.

Masking and selection:
- Causal masking: a compressed position becomes visible once the query has passed its group's last token
  (`inference/model.py:L562-L568`).
- top-k = min(512, T/r), sorted back into position order, with unreachable picks set to −1
  (`inference/model.py:L578-L581`).

**Candidate blocks** (layer 20 only; `inference/model.py:L584-L611`):
- block score = max over its 8 positions.
- The block holding the newest visible position is pinned to +∞.
- The top 2048 blocks are kept, and the mask is expanded back to positions.
- Layer 20 itself selects its top 512 from the *unmasked* scores (`inference/model.py:L570-L576`).

**Attention call** (`inference/model.py:L775-L781`):
- KV set = concat(window KV, shared compressed KV).
- Indices = concat(window slots, compressed top-k + offset), where offset is the window part's length
  (`inference/model.py:L777`).
- One `sparse_attn` softmax runs over the union. The code does not deduplicate a token that appears
  both in the window and as a compressed latent.

### 3.5 Softmax, scale and attention sink
`sparse_attn` (`inference/kernel.py:L310-L403`):

  o_h = Σ_t exp(s_{h,t} − M) · kv_t / ( Σ_t exp(s_{h,t} − M) + exp(sink_h − M) ),
  where s_{h,t} = (q_h · kv_t) / √512.

- The sink is a learned per-head logit with zero value, added only to the denominator
  (`inference/kernel.py:L382-L385`).
- Index −1 contributes nothing (`inference/kernel.py:L360-L364`).
- QKᵀ and PV are BF16 MMAs with fp32 accumulation. P is cast to BF16 before PV
  (`inference/kernel.py:L365`, `inference/kernel.py:L377-L380`).

### 3.6 Grouped low-rank output
- o: [B, S, 64, 512] → inverse RoPE on the last 64 dims (`inference/model.py:L782`) → view
  [B, S, 8, 4096] → FP8 quantise and dequantise in place (`inference/model.py:L786-L787`).
- Then einsum with `wo_a` viewed as [8, 1024, 4096], giving [B, S, 8, 1024]
  (`inference/model.py:L788-L789`). Then `wo_b` [5120, 8192] (`inference/model.py:L790`).
- `wo_a` is block-diagonal over groups: group g projects only heads 8g..8g+7
  (comment `inference/model.py:L784-L785`).

## 4. MoE block (every backbone layer)
Details are in `routing_math.md`. Summary:
- Gate: `layers.L.ffn.gate.weight` BF16 [384, 5120], `gate.bias` F32 [384], `gate.bias_vl` F32 [384]
  (`tensors.json`).
- Scoring is sqrt(softplus(·)) in fp32. The bias is used for selection only. Top-6, renormalised,
  ×1.5 (`inference/model.py:L811-L829`).
- **Routed experts:** 384 per layer (`config.json:n_routed_experts`), top-6
  (`config.json:num_experts_per_tok`).
  - Each is a SwiGLU FFN, 5120 → 2304 → 5120 (`config.json:moe_intermediate_size` = 2304;
    `inference/model.py:L832-L853`).
  - Weights are FP4 E2M1 packed 2 per byte (stored as I8) with an E8M0 scale per 32 inputs:
    - `tensors.json:layers.0.ffn.experts.0.w1.weight` I8 [2304, 2560] + `.scale` F8_E8M0 [2304, 160]
    - `w3` same as w1
    - `w2` I8 [5120, 1152] + `.scale` [5120, 72]
- **Shared expert:** exactly 1 (`config.json:n_shared_experts`; asserted at `inference/model.py:L888`).
  - Same SwiGLU shape, in FP8 E4M3 with 32×32 E8M0 blocks:
    `tensors.json:layers.0.ffn.shared_experts.w1.weight` F8_E4M3 [2304, 5120] + `.scale` [72, 160];
    `w2` [5120, 2304] + `.scale` [160, 72].
- **Activation:** gate' = min(W1 x, 10); up' = clip(W3 x, −10, 10); h = SiLU(gate') ⊙ up' in fp32;
  the routing weight multiplies h *before* W2 (`inference/model.py:L843-L853`;
  `config.json:swiglu_limit` = 10.0, `config.json:hidden_act` = silu).
- **Output:** y = Σ_routed w_e · Expert_e(v) (fp32 accumulate, all-reduce) + Shared(v), cast to bf16
  (`inference/model.py:L891-L906`).

## 5. Dense vs MoE pattern
**All 40 backbone layers are MoE. There are no dense FFN layers.**
- `Block.__init__` always builds `MoE` (`inference/model.py:L931`).
- `tensors.json` has 384 routed experts and 1 shared expert in every one of `layers.0`…`layers.39`
  (script: 15,360 `w1` tensors = 40 × 384). No dense-MLP tensor names exist.
- No `first_k_dense_replace`-style key exists in `config.json`.
- The 3 DSpark stages are also MoE, with 128 experts, top-3 (`config.json:dspark_n_routed_experts`,
  `config.json:dspark_num_experts_per_tok`; `inference/model.py:L142-L149`).

## 6. Final norm, head and sampling
- `norm`: RMSNorm over 5120 with eps 1e-20 (`inference/model.py:L1208`;
  `tensors.json:norm.weight` BF16 [5120]).
- RMSNorm is computed in fp32 and multiplied by the weight in fp32 (`inference/model.py:L281-L293`).
- `head`: `ParallelHead` [129280, 5120] (`tensors.json:head.weight` BF16). It is held in **fp32** in
  memory (`inference/model.py:L1007-L1008`).
- By default only the last position is projected (`inference/model.py:L1010-L1014`). The logits are
  fp32 and all-gathered across ranks (`inference/model.py:L1015-L1018`).
- `sample`: Gumbel-max (probs / Exp(1) noise, then argmax). Temperature 0 means argmax
  (`inference/model.py:L1288-L1295`).
- The README recommends temperature 1.0 and top_p 1.0 (`README.md:L75-L82`).

## 7. Norm epsilon
- Every RMSNorm uses `norm_eps` = 1e-20 (`inference/config.json:norm_eps`;
  `config.json:rms_norm_eps` = 1e-20). In practice that means no epsilon.
- `hc_mixes` uses the same value (`inference/model.py:L955`).
- The Sinkhorn uses `hc_eps` = 1e-6 (`config.json:hc_eps`).

---

## 8. Per-layer role table

Generated by a script that applies the code's selection rules (`inference/model.py:L654-L662`,
`inference/model.py:L500-L503`, `inference/model.py:L747-L749`, `inference/model.py:L726-L737`) to
`config.json` values.

Column notes:
- "KV sets attended" assumes T is large enough to fill the window and the top-k.
- MTP rows (40–42): "window" means the DSpark window of main-model KV plus the 5 draft positions
  (see `dspark_mtp.md`).

| layer | ratio | KV sets attended | compressed-KV producer | own compressor | top-k from | own indexer (q) | index-K from | candidates | Engram before block | RoPE | DSpark capture | MoE E/k |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | window 128 only | - | - | - | - | - | - | - | plain, theta 10000 | - | 384/6 |
| 1 | 0 | window 128 only | - | - | - | - | - | - | yes | plain, theta 10000 | - | 384/6 |
| 2 | 2 | window 128 + top-512 of compressed (1 per 2 tok) | L2 | yes | L2 | yes | L2 | - | - | YaRN x16, theta 160000 | - | 384/6 |
| 3–7 | 2 | window 128 + top-512 of compressed (1 per 2 tok) | L2 | no | L2 | no | - | - | - | YaRN x16, theta 160000 | - | 384/6 |
| 8 | 2 | window 128 + top-512 of compressed (1 per 2 tok) | L8 | yes | L8 | yes | L8 | - | - | YaRN x16, theta 160000 | - | 384/6 |
| 9–13 | 2 | window 128 + top-512 of compressed (1 per 2 tok) | L8 | no | L8 | no | - | - | - | YaRN x16, theta 160000 | - | 384/6 |
| 14 | 2 | window 128 + top-512 of compressed (1 per 2 tok) | L14 | yes | L14 | yes | L14 | - | yes | YaRN x16, theta 160000 | - | 384/6 |
| 15–19 | 2 | window 128 + top-512 of compressed (1 per 2 tok) | L14 | no | L14 | no | - | - | - | YaRN x16, theta 160000 | - | 384/6 |
| 20 | 1 | window 128 + top-512 of compressed (1 per 1 tok) | L20 | yes | L20 | yes | L20 | source (2048 blocks x 8) | - | YaRN x16, theta 160000 | - | 384/6 |
| 21–23 | 1 | window 128 + top-512 of compressed (1 per 1 tok) | L20 | no | L20 | no | - | - | - | YaRN x16, theta 160000 | - | 384/6 |
| 24 | 1 | window 128 + top-512 of compressed (1 per 1 tok) | L20 | no | L24 | yes | L20 | masks to L20 candidates | - | YaRN x16, theta 160000 | - | 384/6 |
| 25–27 | 1 | same | L20 | no | L24 | no | - | - | - | YaRN x16, theta 160000 | - | 384/6 |
| 28 | 1 | same | L20 | no | L28 | yes | L20 | masks to L20 candidates | - | YaRN x16, theta 160000 | - | 384/6 |
| 29–31 | 1 | same | L20 | no | L28 | no | - | - | - | YaRN x16, theta 160000 | - | 384/6 |
| 32 | 1 | same | L20 | no | L32 | yes | L20 | masks to L20 candidates | - | YaRN x16, theta 160000 | - | 384/6 |
| 33–35 | 1 | same | L20 | no | L32 | no | - | - | - | YaRN x16, theta 160000 | - | 384/6 |
| 36 | 1 | same | L20 | no | L36 | yes | L20 | masks to L20 candidates | - | YaRN x16, theta 160000 | - | 384/6 |
| 37–39 | 1 | same | L20 | no | L36 | no | - | - | - | YaRN x16, theta 160000 | yes (block-input stream, mean over 4 copies) | 384/6 |
| 40–42 (mtp.0–2) | 0 | DSpark window (main KV) + 5 draft positions | - | - | - | - | - | - | - | plain, theta 10000 | - | 128/3 |

**INFERRED consequences for removing or skipping layers.**
- Layers 2, 8, 14 and 20 produce state (compressed KV and index keys) that later layers consume.
  Layers 2, 8, 14, 20, 24, 28, 32 and 36 produce top-k index sets that later layers reuse. Dropping or
  skipping one of these layers' attention would break its consumers unless the shared state is
  recomputed elsewhere.
- Because of the CED split, layer 20's compressor is the only producer of long-range KV for the whole
  decoder (layers 20–39), and the same latent feeds layer 20's index keys and candidate pool. Every
  encoder layer (0–19) changes the hidden state that this one projection reads, so removing or
  perturbing any encoder layer changes the global KV seen by all 20 decoder layers. Removing a decoder
  layer other than 20 or 24/28/32/36 changes only that layer's own SWA KV and its residual
  contribution; the decoder's global KV is unchanged.
- Under Decoder SWA Bounded Replay, an engine runs the decoder layers only over the last
  n_win = 128 prompt tokens (tech report p.20 L1011-L1028; vLLM implements it, see
  `text_only_and_removal.md` §3). Encoder layers then sit on the prefill path of every prompt token,
  decoder layers mostly on the decode path. Prefill cost estimates that weight all 40 layers equally
  over-count prefill for such an engine.

## 9. Per-tensor shapes by layer type (from tensors.json)

### 9.1 Tensors present in every backbone layer (shown for layer 0; identical in all 40)

| tensor | dtype | shape | bytes |
|---|---|---|---|
| `attn_norm.weight`, `ffn_norm.weight` | BF16 | [5120] | 10,240 each |
| `hc_attn_fn`, `hc_ffn_fn` | F32 | [24, 20480] | 1,966,080 each |
| `hc_attn_base`, `hc_ffn_base` | F32 | [24] | 96 each |
| `hc_attn_scale`, `hc_ffn_scale` | F32 | [3] | 12 each |
| `attn.attn_sink` | F32 | [64] | 256 |
| `attn.wq_a.weight` / `.scale` | F8_E4M3 / F8_E8M0 | [1280, 5120] / [40, 160] | 6,553,600 / 6,400 |
| `attn.q_norm.weight` | BF16 | [1280] | 2,560 |
| `attn.wq_b.weight` / `.scale` | F8_E4M3 / F8_E8M0 | [32768, 1280] / [1024, 40] | 41,943,040 / 40,960 |
| `attn.wkv.weight` / `.scale` | F8_E4M3 / F8_E8M0 | [512, 5120] / [16, 160] | 2,621,440 / 2,560 |
| `attn.kv_norm.weight` | BF16 | [512] | 1,024 |
| `attn.wo_a.weight` / `.scale` | F8_E4M3 / F8_E8M0 | [8192, 4096] / [256, 128] | 33,554,432 / 32,768 |
| `attn.wo_b.weight` / `.scale` | F8_E4M3 / F8_E8M0 | [5120, 8192] / [160, 256] | 41,943,040 / 40,960 |
| `ffn.gate.weight` | BF16 | [384, 5120] | 3,932,160 |
| `ffn.gate.bias`, `ffn.gate.bias_vl` | F32 | [384] | 1,536 each |
| `ffn.shared_experts.w1.weight` / `.scale` (w3 same) | F8_E4M3 / F8_E8M0 | [2304, 5120] / [72, 160] | 11,796,480 / 11,520 |
| `ffn.shared_experts.w2.weight` / `.scale` | F8_E4M3 / F8_E8M0 | [5120, 2304] / [160, 72] | 11,796,480 / 11,520 |
| `ffn.experts.{0..383}.w1.weight` / `.scale` (w3 same) | I8 (FP4×2) / F8_E8M0 | [2304, 2560] / [2304, 160] | 5,898,240 / 368,640 |
| `ffn.experts.{0..383}.w2.weight` / `.scale` | I8 (FP4×2) / F8_E8M0 | [5120, 1152] / [5120, 72] | 5,898,240 / 368,640 |

Per routed expert: 18,800,640 B. Per layer: 384 experts = 7,219,445,760 B.

### 9.2 Extra tensors by layer type

| layer type (ids) | extra tensors (dtype, shape) |
|---|---|
| plain, window only (0, and all non-source layers 3–7, 9–13, 15–19, 21–23, 25–27, 29–31, 33–35, 37–39) | none |
| Engram, window only (1) | `engram.embed.weight` F8_E4M3 [384006168, 256]; `engram.embed.scale` F8_E8M0 [384006168, 8]; `engram.wkv.weight` F8_E4M3 [25600, 6144] + `.scale` [800, 192]; `engram.q_weight`, `engram.k_weight` BF16 [4, 5120] |
| ratio-2 KV+index source (2, 8) | `attn.compressor.wkv.weight` BF16 [512, 5120]; `attn.compressor.wgate.weight` BF16 [512, 5120]; `attn.compressor.norm.weight` BF16 [512]; `attn.indexer.wq_b.weight` F8_E4M3 [4096, 1280] + `.scale` [128, 40]; `attn.indexer.weights_proj.weight` BF16 [32, 5120]; `attn.indexer.wk.weight` BF16 [128, 512]; `attn.indexer.k_norm.weight` BF16 [128] |
| ratio-2 KV+index source + Engram (14) | the (2, 8) set + the Engram set, with `engram.embed.*` rows = 384016682 |
| ratio-1 KV+index+candidate source (20) | as (2, 8) but **no** `compressor.wgate` |
| index-only source (24, 28, 32, 36) | `attn.indexer.wq_b.weight` + `.scale`, `attn.indexer.weights_proj.weight` (no `wk`/`k_norm`, no compressor) |
| DSpark stage 0 (`mtp.0`) | backbone-like set with 128 experts + `main_proj.weight` F8_E4M3 [5120, 15360] + `.scale` [160, 480]; `main_norm.weight` BF16 [5120] |
| DSpark stage 1 (`mtp.1`) | backbone-like set with 128 experts (gate [128, 5120], bias/bias_vl [128]) |
| DSpark stage 2 (`mtp.2`) | backbone-like set with 128 experts + `norm.weight` [5120]; `markov_head.embed.weight` BF16 [129280, 256]; `markov_head.head.weight` BF16 [129280, 256]; `confidence_head.proj.weight` BF16 [1, 5376] |

Script-verified: the non-expert tensor sets fall into exactly these signatures across layers 0–39.
DSpark stages hold no compressor, indexer or engram tensors.

Global tensors:
- `embed.weight` BF16 [129280, 5120]
- `head.weight` BF16 [129280, 5120]
- `norm.weight` BF16 [5120]
- Vision tensors: see `text_only_and_removal.md`.

## 10. Per-token decode cost of one backbone layer (INFERRED arithmetic, batch 1)

| sub-op | MACs per token | weight bytes read (stored dtype) |
|---|---|---|
| hc mixes (×2) | 983,040 | 3,932,160 (fp32) |
| attention projections (wq_a, wq_b, wkv, wo_a, wo_b) | 126,615,552 | 126,615,552 fp8 + scales (wo_a is bf16 in the reference: +33.5 MB) |
| attention core (ratio>0, full window + top-512) | 64 × 640 × 512 × 2 = 41,943,040 | KV gather, see `kv_cache_and_attention.md` |
| gate | 1,966,080 | 3,932,160 (bf16) |
| 6 routed experts | 212,336,640 | 6 × 18,800,640 = 112,803,840 |
| shared expert | 35,389,440 | 35,424,000 |

Extras on special layers: indexer, compressor and Engram (see the dedicated files).

Whole model at batch 1, native storage dtypes, text only (script over `tensors.json`):
- dense weights read ≈ 8,522,859,968 B
- routed experts ≈ 4,512,153,600 B (6 × 40 × 18,800,640)
- total ≈ 13.04 GB per token before any reuse
