# KV cache and attention state of DeepSeek-V4.1-Flash-1214

Sources:
- `inference/model.py`, `inference/kernel.py`, `inference/generate.py`, `config.json` and `tensors.json`
  at revision `1589ebaad349c28fa53ee02584ff0b48c1728522`.
- **INFERRED** marks arithmetic or reasoning that the code does not state directly.

Two storage views are reported throughout:
- **(R) Reference allocation.** The buffers are created with no dtype argument, so they take the default
  dtype. `generate.py` sets that to bf16 before building the model (`inference/generate.py:L120`,
  `inference/generate.py:L132-L133`).
  - The *values* written into them are quantised and dequantised in place
    (`inference/model.py:L708`, `inference/model.py:L761`, `inference/model.py:L546`).
  - So the reference stores BF16 numbers that happen to lie on an FP8 or FP4 grid.
- **(Q) Packed quantised format.** FP4 values with their block scale, or FP8 with its block scale.
  - The reference never packs the cache.
  - The tech report states this packing for production: a global KV footprint of 890 bytes per
    token, FP4 main KV (E2M1 + one E4M3 scale per 16, RoPE and non-RoPE parts alike, quantised after
    RoPE) and FP8 SWA KV (tech report p.1 L17-L19, p.14 L678-L706).
  - vLLM implements the same records: 528 B SWA, 288 B compressed, 68 B index key (`vllm.md` §4.3).
  - The (Q) totals below are INFERRED arithmetic on these formats. Their 890 B/token sum matches the
    report's figure.

## 1. What each layer caches

| state | where | shape (per sequence) | grows with T? | values written | source |
|---|---|---|---|---|---|
| window KV ring | every layer, MTP included (43) | [128, 512] | no (ring) | post-RoPE kv, FP8 E4M3 qdq, E8M0 scale per 32 (power of two) | `inference/model.py:L664-L669`, `inference/model.py:L701-L721` |
| compressed KV | KV-source layers 2, 8, 14 (ratio 2), 20 (ratio 1) | [max_seq_len / ratio, 512] | yes | post-RoPE pooled latent, FP4 E2M1 qdq, **E4M3 scale per 16** | `inference/model.py:L670-L680`, `inference/model.py:L759-L762` |
| index keys | KV-source layers only (`owns_k`) | [max_seq_len / ratio, 128] | yes | k_norm(W_ik latent), RoPE on last 64, FP4 qdq, E8M0 scale per 32 | `inference/model.py:L517-L525`, `inference/model.py:L537-L547` |
| compressor partial group | ratio-2 sources (2, 8, 14) | kv_state, score_state fp32 [2, 512] each | no | unpooled projections of the current incomplete group | `inference/model.py:L449-L456` |
| Engram hash history | model-level | int64 [max_seq_len] | yes (reference) | compressed token ids | `inference/engram.py:L155-L157`, `inference/engram.py:L164-L167` |

Layers that are not KV sources cache **nothing** that grows with T. They hold only their own 128-slot
window ring. They read the compressed KV of the latest source (`inference/model.py:L764`) and the
index keys through `shared_attn.index_k` (`inference/model.py:L548-L549`, `inference/model.py:L555`).

Element counts come from:
- `config.json:head_dim` = 512
- `config.json:index_head_dim` = 128
- `config.json:sliding_window` = 128
- `config.json:compress_ratios`
- `config.json:kv_source_layer_ids` = [2, 8, 14, 20]

## 2. Sharing across layers (kv_source_layers / index_source_layers)

- `shared_attn` is a single process-wide slot object (`inference/model.py:L1169-L1183`).
  - Each KV source overwrites `compress_kv` (`inference/model.py:L749`) and `index_k`
    (`inference/model.py:L548-L549`).
  - Each index source overwrites `topk_idxs` (`inference/model.py:L737`).
  - Layer 20 writes `candidates` (`inference/model.py:L570-L573`).
- Layers run in order, so a consumer always sees the most recent producer (`inference/model.py:L1170-L1173`).

Resulting groups (script over the config; see the table in `arch_layer_by_layer.md` §8):

| compressed KV + index K producer | consumers (same cache) | top-k index producers within the group |
|---|---|---|
| L2 (ratio 2) | L2–L7 | L2 (used by 2–7) |
| L8 (ratio 2) | L8–L13 | L8 (8–13) |
| L14 (ratio 2) | L14–L19 | L14 (14–19) |
| L20 (ratio 1) | L20–L39 | L20 (20–23), L24 (24–27), L28 (28–31), L32 (32–35), L36 (36–39) |
| none | L0, L1, MTP 40–42 (window only) | n/a |

In the tech report's terms (tech report pp.21-22 L1093-L1104; modes defined at pp.10-11
L491-L546):
- KV + index producers (2, 8, 14, 20) are **Full**-mode layers.
- 24, 28, 32 and 36 are **Reindex**-mode layers.
- All other CSA2 layers are **Reuse**-mode layers.
- Layers 0–19 are the CED encoder and 20–39 the decoder. The L20 group is the decoder, and its one
  cache is computed from layer 20's input, i.e. the encoder's final hidden state (see
  `text_only_and_removal.md` §3).

What differs inside a group:
- Each layer still has its **own** window KV (its own `attn.wkv`, `tensors.json:layers.L.attn.wkv.weight`)
  and its **own** queries.
- It attends to the **same** compressed entries chosen by its group's index producer.
- Layer 20 computes the window KV (`attn.wkv`, FP8) and the compressed KV (`attn.compressor.wkv`, BF16
  weight) with **different** projections of the same input.

## 3. How the indexer selects tokens

For an index-source layer with ratio r (`inference/model.py:L527-L581`):

1. Query: q^I = RoPE(W_iqb · q_r) ∈ R^{32×128}, FP4 qdq.
   - q_r is the attention's own `q_norm(wq_a(x))`.
   - Head weights: w = W_wp · x · 128^{−1/2} · 32^{−1/2} ∈ R^{32}
     (`inference/model.py:L551-L556`).
2. Score every visible compressed position: score_t = Σ_h w_h · ReLU(q^I_h · k_t)
   (`inference/model.py:L557-L558`). With TP, the per-rank head partial sums are all-reduced
   (`inference/model.py:L559-L560`).
3. Causality:
   - Prefill: query i sees compressed j iff j < ⌊(i+1)/r⌋ (`inference/model.py:L564-L566`).
   - Decode: all ⌊T/r⌋ completed groups (`inference/model.py:L567-L568`).
   - **A partially filled ratio-2 group is invisible until it completes.**
4. Two-level filter (only for r = 1, layers ≥ 20):
   - Layer 20 builds the candidate mask: block score = max over 8 positions; the newest block is pinned;
     the top 2048 blocks are kept, i.e. ≤ 16,384 positions (`inference/model.py:L584-L611`).
   - Layers 24/28/32/36 set non-candidate scores to −∞ (`inference/model.py:L574-L576`).
5. Keep top-min(512, ⌊T/r⌋), re-sort by position, map unreachable picks to −1, and add the window
   offset (`inference/model.py:L578-L581`).

**INFERRED** reference cost: the reference computes the *full* score vector even in candidate-masked
layers, and only then masks it (`inference/model.py:L557`, `inference/model.py:L576`).

Per decoded token, the index scoring costs 32 × 128 × (number of visible positions) MACs per index-source
layer:
- At T = 1,048,576: layers 20/24/28/32/36 each score 1,048,576 positions, giving 5 × 4.29 G = 21.5 GMAC.
- Layers 2/8/14 each score 524,288 positions, giving 3 × 2.15 G = 6.4 GMAC.
- An engine that scores only the 16,384 candidate positions in layers 24–36 would cut the first term to
  about 4.3 G + 4 × 0.067 G ≈ 4.6 G (about 2.5× less over all index layers: 27.9 → 11.0 GMAC).
- Production does restrict them. Per the tech report's Hierarchical Sparse Indexer, deeper indexers
  score only the candidate pool, which "changes the per-query cost of deeper indexers from linear in
  context length to constant", and the restriction "is applied identically during training and
  inference" (tech report pp.11-12 L548-L566). vLLM's Blackwell config sets
  `"indexer_sparse_logits":true` (`vllm.md` §2). The reference's full-then-mask scoring is a
  simplification with the same result up to ties.

## 4. How the window and the compressed tokens interact

- A layer with ratio > 0 builds `kv = cat([window_kv, compress_kv])` and
  `idxs = cat([window_slots, compressed_topk + offset])`. It then runs **one** softmax over the union,
  plus the per-head sink (`inference/model.py:L775-L781`; `inference/kernel.py:L358-L385`).
- Attended set per query at decode: ≤ 128 window tokens + ≤ 512 compressed entries.
  - For r = 2, each entry is a softmax-pooled pair of tokens, so 512 entries reach back about
    1,024 tokens' worth of selected content.
  - For r = 1, each entry is one token's separate latent.
- **No exclusion of overlap.** The indexer never masks positions that are already in the window
  (`inference/model.py:L562-L581`). A recent token can therefore appear twice:
  - once as its raw window KV (`attn.wkv`)
  - once as its compressed latent (`compressor.wkv`, a different vector)

  **INFERRED**: presumably this matches training. Flagged in `open_questions.md`.
- Positions and RoPE:
  - Window keys use the token position.
  - A compressed entry uses the position of the first token of its group (j · r)
    (`inference/model.py:L753-L758`).
  - Both use the layer's YaRN θ = 160000 table (`inference/model.py:L681-L699`).
- Prefill:
  - The window part is the whole chunk with a causal 128-wide band (`inference/model.py:L417-L420`).
  - The compressed part is masked by the causal rule above.
  - **INFERRED**: per index layer, the reference first materialises the per-head einsum output
    [S, 32, S/r], then the summed [S, S/r] score (`inference/model.py:L557-L558`).
  - All of these tensors are bf16. The query and the `k_cache` are bf16 under `generate.py`'s default
    dtype, and `weights_proj` is a bf16 Linear (`inference/model.py:L515`).
  - At S = 131,072 and r = 1, that is 1 TiB for the per-head tensor and 32 GiB for the summed matrix,
    per batch element.
  - Long prompts are therefore not practical in the reference, which also has no chunked prefill (see
    `arch_layer_by_layer.md`). The default `max_seq_len` is 4096 (`inference/model.py:L52`), raised to
    65,536 only in interactive mode (`inference/generate.py:L126-L128`).

## 5. Bytes per token per layer

Per-entry sizes:
- window KV: (R) 512 × 2 = 1,024 B; (Q) 512 fp8 + 16 E8M0 = 528 B
- compressed KV: (R) 1,024 B; (Q) 512 × 0.5 + 32 E4M3 scales = 256 + 32 = 288 B
- index key: (R) 128 × 2 = 256 B; (Q) 128 × 0.5 + 4 E8M0 scales = 64 + 4 = 68 B

| layer(s) | growing bytes / token (R) | growing bytes / token (Q, INFERRED) | fixed per sequence |
|---|---|---|---|
| 2, 8, 14 (ratio 2), each | (1,024 + 256) / 2 = **640** | (288 + 68) / 2 = **178** | window ring + compressor state (2 × 2 × 512 × 4 = 8,192 B) |
| 20 (ratio 1) | 1,024 + 256 = **1,280** | 288 + 68 = **356** | window ring |
| every other backbone layer | 0 | 0 | window ring |
| MTP 40–42 (only if DSpark is used) | 0 | 0 | window ring |
| **sum, all layers** | **3 × 640 + 1,280 = 3,200** | **3 × 178 + 356 = 890** | |

Fixed window rings:
- (R): 128 × 512 × 2 = 131,072 B per layer → 40 layers = 5,242,880 B (5.0 MiB); 43 layers = 5,636,096 B.
- (Q): 128 × 528 = 67,584 B per layer → 40 layers = 2,703,360 B; 43 layers = 2,906,112 B.

Engram hash history in the reference: 8 B/token (int64, `inference/engram.py:L156`).
- **INFERRED**: an engine needs only the last 3 compressed ids per sequence.

**INFERRED** comparison: a conventional full cache of one 512-d BF16 latent per token in all 40 layers
would cost 40 × 1,024 = 40,960 B/token. That is 12.8× the reference (R) footprint and 46× the (Q)
footprint.

## 6. Totals at 128K, 500K and 1M context (per sequence, growing part)

The arithmetic uses exact entry counts: ⌊T/2⌋ entries for each ratio-2 source and T entries for
layer 20.

  bytes(T) = 3 · ⌊T/2⌋ · e₂ + T · e₁, with e = (KV + index-K) bytes per entry.
  - (R): e = 1,280
  - (Q): e = 356

| context T | (R) BF16 reference | (Q) packed FP4 + scales (INFERRED) |
|---|---|---|
| 128K = 131,072 | 3 × 65,536 × 1,280 + 131,072 × 1,280 = 251,658,240 + 167,772,160 = **419,430,400 B** (400.00 MiB) | 3 × 65,536 × 356 + 131,072 × 356 = 69,992,448 + 46,661,632 = **116,654,080 B** (111.25 MiB) |
| 500K = 500,000 | 3 × 250,000 × 1,280 + 500,000 × 1,280 = 960,000,000 + 640,000,000 = **1,600,000,000 B** (1.490 GiB) | 3 × 250,000 × 356 + 500,000 × 356 = 267,000,000 + 178,000,000 = **445,000,000 B** (424.39 MiB) |
| (512 Ki = 524,288) | 1,677,721,600 B (1.5625 GiB) | 466,616,320 B (445.00 MiB) |
| 1M = 1,048,576 (`config.json:max_position_embeddings`) | 3 × 524,288 × 1,280 + 1,048,576 × 1,280 = 2,013,265,920 + 1,342,177,280 = **3,355,443,200 B** (3.125 GiB) | 3 × 524,288 × 356 + 1,048,576 × 356 = 559,939,584 + 373,293,056 = **933,232,640 B** (890.00 MiB) |

Add to each figure the fixed rings: (R) 5.0–5.4 MiB, (Q) 2.6–2.8 MiB. In the reference, add the hash
history: 1 MiB at 128K, 4 MB at 500K, 8 MiB at 1M.

Tensor parallelism:
- **INFERRED**: with TP, every rank holds the full cache.
- `wkv` and the compressor are plain, non-sharded `Linear`s (`inference/model.py:L644`,
  `inference/model.py:L446-L448`).
- The cache buffers carry no world_size factor (`inference/model.py:L664-L680`).
- So the KV cache is replicated, not split, across ranks.

## 7. Decode-time KV traffic per token (INFERRED arithmetic, batch 1)

Gathered by `sparse_attn`, per layer with ratio > 0: up to 128 window + 512 compressed rows of 512
dims.
- (R) 640 × 1,024 B = 655,360 B per layer
- (Q) 128 × 528 + 512 × 288 = 215,040 B per layer

Across layers 2–39 (38 layers) plus layers 0–1 (128 rows each):
- (R) 38 × 655,360 + 2 × 131,072 ≈ 25.2 MB/token
- (Q) ≈ 8.3 MB/token

Index-key scan (§3), (R) 256 B × visible positions per index layer:
- At 1M: 5 × 1,048,576 × 256 + 3 × 524,288 × 256 = 1.74 GB/token, unless cached on chip.
- (Q): 5 × 1,048,576 × 68 + 3 × 524,288 × 68 = 463 MB/token.

**INFERRED:** on bandwidth-limited hardware this scan, not the attended KV, dominates long-context
attention traffic, and it grows linearly with T. It still dominates if layers 24–36 score only their
16,384 candidates, as the report's Hierarchical Sparse Indexer specifies (tech report pp.11-12
L548-L566): (Q) ≈ 178 MB/token at 1M from layers 2, 8, 14 and 20 alone, vs 8.3 MB attended.

## 8. Attention numerics summary

| item | value | source |
|---|---|---|
| softmax scale | 512^{−1/2} (no YaRN mscale) | `inference/model.py:L652` |
| sink | per-head fp32 logit `attn_sink` [64], denominator only | `inference/kernel.py:L382-L385`; `tensors.json:layers.0.attn.attn_sink` |
| QK / PV | BF16 MMA, fp32 accumulate, P cast to BF16 | `inference/kernel.py:L365-L380` |
| empty row | finite −1e30 initial max, so all −1 indices give a zero output | `inference/kernel.py:L352-L355` |
| head padding | heads padded to 16 when fewer per rank (64/8 = 8 at TP8) | `inference/kernel.py:L394-L397` |
| indexer scale | 128^{−1/2} · 32^{−1/2} folded into the head weights, ReLU before the weighted sum | `inference/model.py:L513`, `inference/model.py:L556-L558` |
| indexer score dtype | bf16. **INFERRED** from the bf16 operands: the `wq_b` GEMM writes the default dtype (`inference/kernel.py:L299`); `k_cache` is a default-dtype buffer (`inference/model.py:L521-L525`); `weights_proj` is bf16 (`inference/model.py:L515`). Top-k ties are therefore possible | `inference/model.py:L557-L580` |
