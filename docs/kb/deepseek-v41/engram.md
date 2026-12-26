# Engram in DeepSeek-V4.1-Flash-1214 (n-gram hash memory)

Sources:
- `inference/engram.py`, `inference/model.py`, `config.json` and `tensors.json` at revision
  `1589ebaad349c28fa53ee02584ff0b48c1728522`.
- **INFERRED** marks reasoning that goes beyond what the source states.

## 1. What it is, in this code

The docstring summarises it: "Writes an n-gram lookup into the residual stream, gated by how well it
matches that stream" (`inference/model.py:L328-L333`). It has two parts.

1. **Hashing**, in `inference/engram.py`. It runs once per forward, before the embedding
   (`inference/model.py:L1255`).
   - Each position is mapped to 24 row ids. These cover the 2-, 3- and 4-grams ending at that position,
     hashed with 8 independent hash functions ("heads") per n-gram size.
   - Each (n-gram size, head) pair has its own prime-sized bucket range in a per-layer table
     (`inference/engram.py:L86-L126`, `inference/engram.py:L129-L184`).
2. **Lookup + gated write**, in `ParallelEngramEmbedding` and `Engram` (`inference/model.py:L296-L365`).
   - The 24 rows are fetched and dequantised from FP8.
   - They are projected to one key per hyper-connection copy plus one shared value.
   - The value is added to each copy, scaled by a sigmoid gate computed from that copy and its key.

Applied at layers 1 and 14 (`config.json:engram_layer_ids` = [1, 14]), before the block runs
(`inference/model.py:L1265-L1266`). DSpark stages have no Engram: `DSparkBlock` calls `Block.__init__`
without a layout (`inference/model.py:L1108-L1109`), and `tensors.json` has no `mtp.*.engram.*`.

## 2. Configuration

| key | value | meaning (code) |
|---|---|---|
| `config.json:engram_layer_ids` | [1, 14] | blocks with an Engram (`inference/model.py:L933-L934`) |
| `config.json:engram_max_ngram_size` | 4 | n-gram sizes 2..4, so 3 sizes (`inference/engram.py:L90-L92`) |
| `config.json:engram_n_heads` | 8 | hash functions per n-gram size |
| `config.json:engram_head_dim` | 256 | row width |
| `config.json:engram_vocab_size` | 16,000,000 | primes are searched upward from 15,999,999 (`inference/engram.py:L112`) |
| `config.json:engram_num_embeddings` | [384,006,168, 384,016,682] | table rows per layer |
| `config.json:engram_compressed_vocab_size` | 99,092 | size of the normalised token vocabulary (asserted, `inference/engram.py:L145-L146`) |
| `config.json:engram_pad_token_id` | 2 | its compressed id fills missing history (`inference/engram.py:L147`) |

n_hash_cols = (max_ngram_size − 1) · n_heads = 3 · 8 = 24 rows per token per layer
(`inference/model.py:L344`).

## 3. Hashing math (`NgramHashState.forward`, `inference/engram.py:L159-L184`)

**Step 0: compressed token map** (`inference/engram.py:L17-L61`). Every tokenizer id is decoded with the
raw Rust tokenizer, then normalised:
- NFKC, then NFD
- strip accents
- lowercase
- collapse whitespace to " "
- keep a lone space via a private-use sentinel
- strip

Ids whose normalised strings are equal share one compressed id. Partial-UTF-8 byte tokens are keyed by
their raw token string. The result must have exactly 99,092 classes (`inference/engram.py:L145-L146`).
This requires the tokenizer at model build time (`inference/model.py:L1200-L1203`).

**Step 1: history window.** For position p and shift s = 0..3:
- t_s = c[p − s], where c is the compressed id.
- t_s is replaced by `pad_id` if p < s, or if any token in p−s..p is DEAD.
- An image-span token is DEAD = −1 (`inference/engram.py:L164-L174`).
- Blocking is cumulative ("look-back stops"), and the history persists across prefill and decode in
  `cache` (`inference/engram.py:L167`, `inference/engram.py:L170-L174`).

**Step 2: multipliers** (`inference/engram.py:L64-L83`). For engram layer ℓ and shift s:
- m_{ℓ,s} = 2 · U_{ℓ,s} + 1, i.e. odd.
- U is drawn from `np.random.default_rng(10007 · ℓ).integers(0, B)`.
- B = ⌊⌊(2^63 − 1) / 99,092⌋ / 2⌋ = 46,539,438,283,891 (computed), so t · m cannot
  overflow int64.

**Step 3: rolling XOR hash** (`inference/engram.py:L177-L184`):

```
P_s     = t_s · m_{ℓ,s}                                   (int64)
H_n     = P_0 ⊕ P_1 ⊕ … ⊕ P_{n-1}                        n = 2, 3, 4   (the n-gram ending at p)
id_{n,h} = (H_n mod prime_{ℓ,n,h}) + offset_{ℓ,n,h}        h = 0..7
```
- `offset` is the cumulative sum of the primes in (n, h) order (`inference/engram.py:L148-L149`).
- The output has shape [B, L, n_engram_layers = 2, 24] (`inference/engram.py:L162`), and layer ℓ takes
  its slice (`inference/model.py:L1266`).

**Step 4: primes** (`inference/engram.py:L102-L126`).
- For each layer, for each n-gram size, the next 8 primes above 15,999,999 that have not been used yet.
- The `seen` set is global, so the ranges are disjoint across layers.

Reproduced by an independent trial-division computation (re-implementation; result verified against the config):
- Layer 1 gets the 24 primes 16,000,057 … 16,000,463. They sum to **384,006,168**.
- Layer 14 gets 16,000,477 … 16,000,889. They sum to **384,016,682**.
- Both equal `config.json:engram_num_embeddings` exactly. Each table is therefore the concatenation of
  24 disjoint sub-tables of about 16.0M rows, one per (n-gram size, head).

**Dependence: token ids only.** The row ids depend only on the token ids at positions p−3..p, the image
mask, and fixed constants (primes, multipliers, token map). They never depend on hidden states
(`inference/engram.py:L159-L184`).
- In this code they are computed for all positions and both layers before layer 0 runs
  (`inference/model.py:L1255`).

## 4. Tables: shapes and sizes (`tensors.json`)

| tensor | dtype | shape | bytes |
|---|---|---|---|
| `layers.1.engram.embed.weight` | F8_E4M3 | [384006168, 256] | 98,305,579,008 |
| `layers.1.engram.embed.scale` | F8_E8M0 | [384006168, 8] | 3,072,049,344 |
| `layers.14.engram.embed.weight` | F8_E4M3 | [384016682, 256] | 98,308,270,592 |
| `layers.14.engram.embed.scale` | F8_E8M0 | [384016682, 8] | 3,072,133,456 |
| **tables total** | | | **202,758,032,400 B = 188.83 GiB** (39.7% of the checkpoint) |
| `layers.{1,14}.engram.wkv.weight` | F8_E4M3 | [25600, 6144] | 157,286,400 each |
| `layers.{1,14}.engram.wkv.scale` | F8_E8M0 | [800, 192] | 153,600 each |
| `layers.{1,14}.engram.q_weight`, `k_weight` | BF16 | [4, 5120] | 40,960 each |

Format details:
- Rows are FP8 E4M3 with one E8M0 scale per 32 elements, so 8 scales per 256-d row and
  8 + 8/32 = 8.25 bits per value (`inference/model.py:L307-L310`).
- Each row costs 256 + 8 = 264 B.
- `wkv` is an ordinary FP8 Linear with 32×32 blocks (`inference/model.py:L345`, `inference/model.py:L225-L233`).
- Shapes check: in = 24 × 256 = 6144; out = d · (hc_mult + 1) = 5120 · 5 = 25600.

Tensor-parallel layout:
- Each rank holds ⌈rows / world_size⌉ rows (`inference/model.py:L303-L305`). Off-rank ids are zeroed,
  and the partial lookups are all-reduced (`inference/model.py:L312-L325`).
- `convert.py` pads the last shard with weight 0 and scale value 1 (`inference/convert.py:L135-L141`).

## 5. Gated write into the hyper-connection stream (`Engram.forward`, `inference/model.py:L350-L365`)

With X ∈ R^{4×5120} (the 4 hc copies of one token) and the 24 hash ids:

```
E      = dequant(table[ids])                    [24, 256] -> bf16 (L317-L320)
kv     = W_ekv · flatten(E)                     [25600]   FP8 GEMM (L353)
key_k  = kv[k·5120:(k+1)·5120]   k = 0..3       one key per hc copy (L354-L355)
value  = kv[20480:25600]                        shared value (L354)
w_k    = q_weight_k ⊙ k_weight_k                [4, 5120], only the product is used (L356)
dot_k  = ( Σ_i X_k,i · w_k,i · key_k,i ) · rsqrt(mean_i X_k,i² + ε) · rsqrt(mean_i key_k,i² + ε) / √5120   (L359-L360)
gate_k = sigmoid( sign(dot_k) · sqrt(max(|dot_k|, 1e-6)) )      "signed sqrt before the sigmoid" (L361-L362)
X'_k   = X_k + gate_k · value                   fp32, cast back to bf16 (L365)
```

- ε = `norm_eps` = 1e-20 (`inference/model.py:L346`).
- The normalisation is per (token, copy), over the 5120 dims, "NOT jointly over the copies"
  (`inference/model.py:L358`).
- For image tokens, `token_mask = False` forces gate_k = 0 (`inference/model.py:L363-L364`,
  `inference/model.py:L1254`).
- The write happens **before** the block's `hc_mixes`/`hc_pre`. It changes all 4 copies, so it reaches:
  - the block's attention input, through `pre_mix`
  - the residual through the `comb` mixing
  - the DSpark capture, if Engram sat at a target layer (it does not)

  (`inference/model.py:L1264-L1270`)

## 6. Compute and bytes per token (INFERRED arithmetic from the shapes above)

| item | per Engram layer | both layers |
|---|---|---|
| table rows read | 24 × 264 B = 6,336 B | 12,672 B |
| dequant | 6,144 values | 12,288 |
| `wkv` GEMM | 6,144 × 25,600 = 157,286,400 MACs | 314.6 M MACs |
| `wkv` weight bytes (batch 1, read once per step) | 157,286,400 + 153,600 B | 314.9 MB |
| gate | 4 × 5120 × ~3 FLOPs | negligible |

Access pattern:
- 24 random rows per token per layer, one in each of 24 disjoint ~16M-row sub-tables.
- Each sub-table holds about 16.0M × 264 B ≈ 4.2 GB.
- **INFERRED**: there is no locality to exploit inside one token. Across tokens, a repeated n-gram (code
  often repeats identifiers) hits the same rows, so an LRU row cache keyed by row id could help. The hit
  rate is unknown and needs measurement.

## 7. Offload and prefetch implications (INFERRED)

1. **The tables can live off-GPU** (host RAM or NVMe). Addressing depends only on token ids (§3), and
   the per-token payload is only 12.7 KB.
   - At 20 tokens/s that is about 960 random reads of 264 B per second per sequence.
   - In 4 KiB-page terms that is roughly 1k IOPS, far below NVMe capability.
2. **Prefetch window:**
   - In decode, the newest token is known only after sampling. Its hash ids can be computed
     immediately (cheap integer ops).
   - The layer-1 Engram then has to wait only for layer 0's compute.
   - The layer-14 Engram has 14 layers of slack.
   - With speculative drafts, the rows for drafted tokens could be fetched even earlier.
3. **The dense projection stays hot.** `wkv` (157 MB per layer, FP8) is read for every token, so the
   dense part of Engram behaves like an extra 0.31B-parameter dense layer.
4. **It cannot simply be dropped.** Engram is a residual write at layers 1 and 14 in the main path. No
   code path skips it when its weights exist (`inference/model.py:L1265-L1266`). Its quality impact is
   unknown without an ablation, so see `open_questions.md`.
5. **Hash reproducibility risks:**
   - The token map depends on the `tokenizers` normalisers.
   - The multipliers depend on NumPy's `default_rng` (PCG64) stream.
   - `requirements.txt` pins neither `tokenizers` nor `numpy` (`inference/requirements.txt:L3`,
     `inference/requirements.txt:L5`).
   - The 99,092-class assertion catches some mismatches (`inference/engram.py:L145-L146`), but not a
     changed RNG stream.
