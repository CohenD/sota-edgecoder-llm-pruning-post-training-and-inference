# Numerics, kernels and checkpoint format of DeepSeek-V4.1-Flash-1214

Sources:
- `inference/model.py`, `inference/kernel.py`, `inference/convert.py`, `config.json`, `tensors.json`
  and `index.json` at revision `1589ebaad349c28fa53ee02584ff0b48c1728522`.
- **INFERRED** marks reasoning that goes beyond what the source states.

## 1. Checkpoint at a glance

Totals (script over `tensors.json`, cross-checked with `index.json`):
- 96,085 tensors in 48 shards.
- `index.json:metadata.total_size` = 510,286,023,000 B. This equals the sum of `nbytes` in
  `tensors.json`, and the name sets are identical.
- 510,286,023,000 B = **475.24 GiB**.

HF quantisation config (`config.json:quantization_config`):
- `quant_method` "fp8"
- `activation_scheme` "dynamic"
- `weight_block_size` [32, 32]
- `scale_fmt` "ue8m0"
- `expert_dtype` "fp4"
- The top-level `config.json:dtype` "bfloat16" describes the unquantised tensors.

Bytes by on-disk dtype (script):

| dtype | tensors | bytes |
|---|---|---|
| I8 (packed FP4 E2M1, 2 per byte) | 47,232 | 278,585,671,680 |
| F8_E4M3 | 357 | 204,015,223,296 |
| F8_E8M0 (scales) | 47,589 | 23,563,015,184 |
| BF16 | 520 | 3,952,883,712 |
| F32 | 387 | 169,229,128 |

Shard placement and byte layout (added in KB 1.2.0; `index.json` weight map and the safetensors
header `data_offsets` of `model-00005-of-00048.safetensors`, read with HTTP range requests):
- Each backbone layer's tensors sit in one shard (`layers.0.*` in shard 3, ..., `layers.39.*` in
  shard 42), except the Engram tables and projections of layers 1 and 14, which are in shards 47
  and 48. DSpark (`mtp.*`) is in shards 44-46.
- Layer shards also hold vision tensors (8 or 3 per shard, from the index). In shard 5
  (`layers.2`, header read), the non-expert tensors come first, then the `.scale` tensors of all 384
  routed experts in one contiguous region (data-section offsets 44,668,888-469,342,168), then their
  packed `.weight` tensors (from 636,624,600 on). That the other layer shards follow the same order is
  INFERRED, not checked.
- Experts are ordered by the **string** form of their index (`experts.0`, `experts.1`,
  `experts.10`, `experts.100`, ...), so experts with consecutive ids are not adjacent in the file.
  Within one expert, `w1`, `w2`, `w3` weights are contiguous (17,694,720 B) and so are its three
  scales (1,105,920 B).
- INFERRED consequence: a reader that fetches one expert needs two byte ranges (scales and weights),
  and fetching a whole layer's experts is one long sequential read of about 7.2 GB.

| class | on-disk format | block / scale tensor | effective bits per weight (incl. scales) | in-memory dtype in the reference |
|---|---|---|---|---|
| routed experts `ffn.experts.E.w{1,2,3}` (backbone + DSpark) | FP4 E2M1 packed along K (input dim) in I8, e.g. [2304, 2560] for logical [2304, 5120] | `.scale` F8_E8M0 [out, in/32] (1×32 blocks along K), e.g. [2304, 160], [5120, 72] | 4 + 8/32 = **4.25** (MXFP4-style) | `float4_e2m1fn_x2` view (`inference/convert.py:L180-L181`; `inference/model.py:L219-L224`) |
| attention `wq_a, wq_b, wkv, wo_b`; shared experts; `indexer.wq_b`; `engram.wkv`; `mtp.0.main_proj` | FP8 E4M3 | `.scale` F8_E8M0 [⌈out/32⌉, ⌈in/32⌉] (32×32 blocks) | 8 + 8/1024 = **8.008** | FP8 + E8M0 (`inference/model.py:L225-L233`) |
| attention `wo_a` | FP8 E4M3 + 32×32 E8M0 | `.scale` [256, 128] | 8.008 on disk | **BF16** after `convert.py` dequantises it (`inference/convert.py:L157-L173`; `inference/model.py:L646-L650`) |
| Engram tables `engram.embed.weight` | FP8 E4M3 [rows, 256] | `engram.embed.scale` F8_E8M0 [rows, 8] (1×32 per row) | 8 + 8/32 = **8.25** | FP8 + E8M0, dequantised per looked-up row (`inference/model.py:L307-L320`) |
| embedding, LM head | BF16 [129280, 5120] | none | 16 | embed bf16; **head fp32** (`inference/model.py:L1007-L1008`) |
| gate weight | BF16 [384, 5120] / [128, 5120] | none | 16 | bf16, computed in fp32 (`inference/model.py:L807`, `inference/model.py:L813`) |
| gate bias / bias_vl, attn_sink, hc_* | F32 | none | 32 | fp32 (`inference/model.py:L640`, `inference/model.py:L808-L809`, `inference/model.py:L942-L948`) |
| compressor `wkv`/`wgate` | BF16 [512, 5120] | none | 16 | **fp32** for ratio 2, bf16 for ratio 1 (`inference/model.py:L444-L448`) |
| indexer `wk` [128, 512], `weights_proj` [32, 5120] | BF16 | none | 16 | bf16 (`inference/model.py:L515`, `inference/model.py:L518`) |
| Engram `q_weight`, `k_weight` [4, 5120] | BF16 | none | 16 | default dtype (`inference/model.py:L347-L348`) |
| norms (all RMSNorm weights) | BF16 | none | 16 | default dtype (`inference/model.py:L286`) |
| DSpark `markov_head.{embed,head}` [129280, 256] | BF16 | none | 16 | embed bf16; head **fp32** (`inference/model.py:L1083-L1084`) |
| DSpark `confidence_head.proj` [1, 5376] | BF16 | none | 16 | **fp32** (`inference/model.py:L1096`) |
| vision tower, aligner, image delimiters | BF16 | none | 16 | defined in `inference/vision.py` (not mapped here) |

Notes on the formats:
- E8M0 (`float8_e8m0fnu`) is an unsigned power-of-two scale, 2^(e−127), with no mantissa. The globals
  fix it as the scale dtype (`inference/model.py:L29-L30`).
- FP4 packing: element 2i sits in the low nibble and 2i+1 in the high nibble (`inference/convert.py:L31-L34`).
- E2M1 code table: {0, 0.5, 1, 1.5, 2, 3, 4, 6} with a sign bit (`inference/convert.py:L13-L15`).

## 3. Activation numerics (dynamic)

Every quantised GEMM quantises its input on the fly (`inference/model.py:L181-L207`):
- The activation becomes FP8 E4M3, one scale per 32 consecutive elements along K, rounded **up** to a
  power of two (ue8m0) and stored as E8M0 (`inference/model.py:L187`, `inference/model.py:L197`;
  `inference/kernel.py:L36-L37`, `inference/kernel.py:L76-L80`).
- With an FP8 weight this feeds `fp8_gemm`. With an FP4 weight it feeds `fp4_gemm`.
- Outputs are written in the default dtype, bf16 under `generate.py` (`inference/kernel.py:L299`,
  `inference/kernel.py:L583`).

Simulated quantisation (quantise and dequantise in place; the result stays bf16) at these points:

| tensor | format | source |
|---|---|---|
| window KV (all layers, incl. DSpark) | FP8 E4M3, E8M0 per 32 | `inference/model.py:L708`, `inference/model.py:L1044`, `inference/model.py:L1064` |
| compressed KV latent | FP4 E2M1, **E4M3 scale per 16** | `inference/model.py:L760-L761` |
| indexer keys and queries | FP4 E2M1, E8M0 per 32 | `inference/model.py:L546`, `inference/model.py:L553` |
| attention output before `wo_a` | FP8 E4M3, E8M0 per 32 | `inference/model.py:L787`, `inference/model.py:L1073` |

Other numerics:
- Expert SwiGLU clamps keep activations in range: gate ≤ 10, up ∈ [−10, 10] (`inference/model.py:L847-L849`).
- fp32 is used for the RMSNorm internals (`inference/model.py:L289-L293`), the gate
  (`inference/model.py:L813`), the hc mixing (`inference/model.py:L954-L957`, `inference/model.py:L961`,
  `inference/model.py:L967`), the Engram gate (`inference/model.py:L355-L365`), the MoE accumulator
  (`inference/model.py:L895`), the TP all-reduces (`inference/model.py:L273-L275`) and the logits
  (`inference/model.py:L1014`).
- The residual hc stream is stored as bf16 between sublayers (`inference/model.py:L968`).

## 4. kernel.py: what each kernel does

All kernels are TileLang JIT kernels (`tilelang==0.1.12`, `inference/requirements.txt:L8`). They are
compiled with warp specialisation and TMA lowering **disabled** (`inference/kernel.py:L9-L12`).

| kernel | lines | operation | numerics |
|---|---|---|---|
| `fast_log2_ceil`, `fast_pow2`, `fast_round_scale` | `inference/kernel.py:L22-L37` | Compute ⌈log2 x⌉ and 2^n by IEEE bit manipulation. scale = 2^⌈log2(amax/max)⌉ | Power-of-two rounding upward, so x/s never exceeds max |
| `act_quant_kernel` / `act_quant` | `inference/kernel.py:L40-L124` | Block-wise FP8 E4M3 quantisation of rows; tile 32 rows × `block_size` cols, 128 threads. `inplace=True` writes quant→dequant back to the input dtype | amax clamped ≥ 1e-4; scale = amax/448, or the power-of-two round-up when `scale_fmt` is set; values clipped to ±448; scales emitted as E8M0 or fp32 |
| `fp4_quant_kernel` / `fp4_act_quant` | `inference/kernel.py:L127-L204` | Block-wise FP4 E2M1 (max 6) quantisation; optional in-place dequant | E8M0 path: amax ≥ 6·2^−126, scale = 2^⌈log2(amax/6)⌉. E4M3 path (compressed KV): amax ≥ 6·2^−9, scale = e4m3(amax/6), rounded to nearest, so values can clip at ±6 (**INFERRED** from the rounding). Comment "Training's compressed KV" (`inference/kernel.py:L161`) |
| `fp8_gemm_kernel` / `fp8_gemm` | `inference/kernel.py:L207-L307` | C[M,N] = A[M,K] · B[N,K]ᵀ with FP8 A (per row × K-block scale) and FP8 B (per N-block × K-block scale); block_M 32, block_N 128, block_K = 32 or 128 | FP8 MMA per K-block into an fp32 fragment, then scaled by s_a[i] · s_b[j] into a **separate fp32 accumulator** (`inference/kernel.py:L266-L270`); output bf16 |
| `sparse_attn_kernel` / `sparse_attn` | `inference/kernel.py:L310-L403` | Gathered sparse attention: one CTA per (query position, batch), 256 threads, iterating over the top-k index list in blocks of 64; K = V = gathered rows; online softmax; learned sink | bf16 operands, fp32 scores and accumulators; P cast to bf16 for PV; finite −1e30 initial max; heads padded to 16 (`inference/kernel.py:L394-L402`) |
| `hc_split_sinkhorn_kernel` / `hc_split_sinkhorn` | `inference/kernel.py:L406-L474` | Per token (64 threads): split 24 mixes into pre (sigmoid + eps), post (2·sigmoid) and comb (row softmax + eps, then 1 + 19 alternating column/row normalisations) | fp32 throughout |
| `fp4_gemm_kernel` / `fp4_gemm` | `inference/kernel.py:L477-L591` | C = A_fp8 · B_fp4ᵀ: loads FP4 [128 × 32] tiles, casts FP4→FP32→FP8 in shared memory (`inference/kernel.py:L538-L540`), then runs FP8×FP8 MMA with block_K = 32 | E2M1 values are exactly representable in E4M3, so the up-cast is exact. The weight E8M0 scale (per 32 on K) and the activation scale are applied per K-block into an fp32 accumulator. Output bf16 |

Hardware assumptions:
- Stated or implied by the code:
  - CUDA with NCCL (`inference/generate.py:L113-L119`).
  - torch ≥ 2.10, needed for the `float4_e2m1fn_x2` and `float8_e8m0fnu` dtypes
    (`inference/requirements.txt:L1`).
- **INFERRED**:
  - The `T.gemm` calls on `float8_e4m3` operands need FP8 tensor cores, i.e. NVIDIA SM89 or newer
    (Ada/Hopper/Blackwell).
  - FP4 is never fed to tensor cores directly. It is up-cast to FP8 in shared memory, so Blackwell's
    native FP4 MMA is not used.
  - Disabling TMA and warp specialisation removes the dependence on Hopper-only features.
  - At TP = 1 (64 heads), `sparse_attn` keeps q, o and a KV tile in shared memory: about
    (2 · 64 · 512 + 64 · 512) · 2 B ≈ 192 KiB, plus score tiles. That may exceed consumer-GPU limits of
    about 100 KiB per block. At TP = 8 (8 heads padded to 16) it is about 96 KiB. This is unverified;
    see `open_questions.md`.

## 5. convert.py: HF checkpoint to inference format

`main` (`inference/convert.py:L80-L189`). Exact transformations:

1. **Name normalisation** (`inference/convert.py:L104-L115`):
   - strip `model.`
   - skip `mtp.*.embed.weight` / `mtp.*.head.weight` (tied)
   - `self_attn`→`attn`
   - `mlp`→`ffn`, except under `vision.`
   - `weight_scale_inv`→`scale`
   - `e_score_correction_bias`→`bias`

   **Applying these rules (a string-only re-implementation) to all 96,085 names in `tensors.json`
   changes 0 names and skips 0.** The published checkpoint already uses the inference naming
   (`layers.N.attn…`, `ffn`, `.scale`, `gate.bias`).
2. **Sharding key** (`inference/convert.py:L116-L126`):
   - If the name contains any of `hc`, `attn_sink`, `tie2eid`, `tid2eid`, `ape` or `image_`, the key is
     the last name component. Otherwise it is the second-to-last.
   - `mapping` gives the split dimension (`inference/convert.py:L56-L64`).
   - The mapping's renames are identities.

   | key | split dim | tensors affected (script) |
   |---|---|---|
   | `embed` | 0 | `embed.weight`, `mtp.2.markov_head.embed.weight` (the Engram table is handled by the branch below) |
   | `head` | 0 | `head.weight`, `mtp.2.markov_head.head.weight` |
   | `wq_b` | 0 | `attn.wq_b.weight`/`.scale`, `attn.indexer.wq_b.weight`/`.scale` (backbone + mtp) |
   | `wo_a` | 0 | `attn.wo_a.weight`/`.scale` |
   | `wo_b` | 1 | `attn.wo_b.weight`/`.scale` |
   | `attn_sink` | 0 | `attn.attn_sink` |
   | `weights_proj` | 0 | `attn.indexer.weights_proj.weight` |
   | everything else | replicated | wq_a, wkv, norms, gate, hc_*, shared experts, compressor, indexer wk, Engram wkv / q / k, main_proj, confidence, vision, aligner, image_* |

3. **Routed experts** go to rank i if i · E/mp ≤ idx < (i+1) · E/mp, with
   idx = `name.split(".")[-3]` (`inference/convert.py:L129-L134`).
   - E is inferred from the names separately for the backbone and `mtp.` (`inference/convert.py:L67-L77`).
     The regex gives 384 and 128 (script).
   - E must be divisible by mp (`inference/convert.py:L97`).
4. **Engram table rows** are split into ⌈rows/mp⌉-row shards. The last shard is padded with 0 (weight)
   or 1 (scale) (`inference/convert.py:L135-L141`).
5. **`wo_a` dequantisation** to BF16: weight × scale broadcast over 32×32 (or 128×128) blocks, and the
   scale tensor is removed (`inference/convert.py:L157-L173`). The model's `wo_a` is declared bf16
   (`inference/model.py:L646-L650`) and used in an einsum (`inference/model.py:L788-L789`).
6. **Expert dtype** (`inference/convert.py:L174-L181`):
   - default / `--expert-dtype fp4`: the int8 storage is reinterpreted as `float4_e2m1fn_x2`, with no
     data change.
   - `--expert-dtype fp8`: `cast_e2m1fn_to_e4m3fn` (`inference/convert.py:L18-L53`). For each 32×32
     block:
     - block scale S = max_r(s_r) / 2^6
     - per-row multiplier o_r = s_r / S, a power of two ≤ 64
     - FP8 value = fp4 · o_r (≤ 6 · 64 = 384 < 448)
     - S is written as the E8M0 [out/32, in/32] scale
   - **INFERRED** on the "losslessly" docstring: the cast is exact only if, within each 32×32 block,
     max(s)/min(s) ≤ 2^14. Below that, 0.5 · o_r drops under E4M3's smallest subnormal, 2^−9.
   - **INFERRED** pairing: FP8 experts need `expert_dtype` ≠ "fp4" in the runtime config, so that
     `MoE` builds FP8 `Linear`s (`inference/model.py:L874`).
7. Output: one `model{i}-mp{mp}.safetensors` per rank (`inference/convert.py:L182`). Tokenizer files
   are copied (`inference/convert.py:L184-L189`).
8. Integrity: the set of seen names must equal the index's `weight_map` (`inference/convert.py:L148-L152`).

Converted sizes (script):

| format | bytes | GiB | notes |
|---|---|---|---|
| HF checkpoint | 510,286,023,000 | 475.24 | |
| converted, FP4 experts (sum over ranks) | 511,727,454,552 | 476.58 | `wo_a` BF16 (+1,441,431,552 B over 43 layers); Engram padding < mp rows |
| converted, FP8 experts | 773,445,634,392 | 720.33 | 15,744 experts × 35,424,000 B |

Reference **in-memory** additions over the FP4-converted file, from fp32 up-casts:
- head +1,323,827,200 B
- Markov head +66,191,360 B
- ratio-2 compressor weights +31,457,280 B
- confidence head +10,752 B

## 6. Byte inventory by component (HF checkpoint; sums to the total)

Script over `tensors.json`. Params count FP4 as 2 per byte and exclude scale tensors. Bytes include the
scales.

| component | params | bytes | GiB | share | eff. bits |
|---|---|---|---|---|---|
| routed experts (40 × 384) | 543,581,798,400 | 288,777,830,400 | 268.945 | 56.59% | 4.250 |
| Engram tables (2 layers) | 196,613,849,600 | 202,758,032,400 | 188.833 | 39.73% | 8.250 |
| DSpark routed experts (3 × 128) | 13,589,544,960 | 7,219,445,760 | 6.724 | 1.41% | 4.250 |
| attention core (wq_a, wq_b, wkv, wo_a, wo_b, q/kv norm, sink; 40 layers) | 5,064,696,320 | 5,069,721,600 | 4.722 | 0.99% | 8.008 |
| shared experts (40) | 1,415,577,600 | 1,416,960,000 | 1.320 | 0.28% | 8.008 |
| embedding | 661,913,600 | 1,323,827,200 | 1.233 | 0.26% | 16 |
| LM head | 661,913,600 | 1,323,827,200 | 1.233 | 0.26% | 16 |
| vision tower + aligner + image delimiters | 485,268,480 | 970,536,960 | 0.904 | 0.19% | 16 |
| DSpark dense (attn, shared experts, gates, hc, main_proj, Markov, confidence, norms) | 635,817,570 | 713,428,872 | 0.664 | 0.14% | 8.98 |
| Engram projections (wkv, q/k_weight) | 314,654,720 | 315,043,840 | 0.293 | 0.06% | 8.01 |
| router (gate.weight, bias, bias_vl; 40 layers) | 78,673,920 | 157,409,280 | 0.147 | 0.03% | 16.0 |
| hyper-connection params (40 layers) | 39,323,760 | 157,295,040 | 0.146 | 0.03% | 32 |
| compressor + indexer | 61,868,544 | 81,835,008 | 0.076 | 0.02% | 10.58 |
| norms (attn/ffn × 40, final) | 414,720 | 829,440 | 0.001 | 0.00% | 16 |
| **total** | **763,205,315,794** | **510,286,023,000** | **475.241** | 100% | |

Useful subtotals (script):
- Bytes per routed expert: **18,800,640 B** (17.93 MiB).
  - w1, w3: 5,898,240 + 368,640 B each.
  - w2: 5,898,240 + 368,640 B.
  - One expert slot across 40 layers: 752,025,600 B (0.70 GiB).
- Text-only backbone without Engram tables, DSpark or vision, **keeping** Engram projections:
  551,880,835,184 params, 298,624,579,008 B (278.12 GiB).
  - Dropping the Engram projections too: 551,566,180,464 params, 298,309,535,168 B (277.82 GiB).
- Text-only with Engram, without DSpark: 501,382,611,408 B (466.95 GiB).
- Text-only with Engram and DSpark: 509,315,486,040 B (474.34 GiB).
- Active parameters per decoded token: 16.13B.
  - routed 6 × 40 × 35,389,440 = 8.493B
  - attention 5.065B
  - shared 1.416B
  - head 0.662B
  - Engram projections 0.315B
  - router 0.079B
  - hc 0.039B
  - compressor/indexer 0.062B
- Bytes read per decoded token at batch 1 (stored dtypes, text):
  - dense 8,522,859,968 B
  - routed 4,512,153,600 B
  - Engram rows 12,672 B
  - The reference reads more, because it holds `wo_a` in bf16 (+1.34 GB) and the head in fp32 (+1.32 GB).

### Reconciliation with `docs/architecture/deepseek_v41_flash_1214.md`

Every row of that doc's inventory table matches the script above to its stated precision:
- 543.58B / 268.95 GiB
- 196.61B / 188.83
- 13.59B / 6.72
- 5.06B / 4.72
- 1.42B / 1.32
- 0.66B / 1.23 ×2
- 0.49B / 0.90
- 0.64B / 0.66
- 0.50B / 0.66
- total 763.2B / 475.24

Its "Engram projections, router, hyper-connections, indexer, compressor, norms" row is the sum of my
last five rows: 494,935,664 params, 0.663 GiB.

Its "Backbone without Engram, DSpark or vision: 551.9B" matches only if the 0.31B Engram projections are
*kept* (551.88B). It is 551.57B if they are dropped too. Its active-parameter (≈16.1B) and
bytes-per-token (dense ≈ 8.5 GB, routed ≈ 4.5 GB) figures match.

Nuances that doc does not state:
1. The converted inference checkpoint is 1.34 GiB larger (bf16 `wo_a`).
2. The reference holds the head in fp32.
3. Its "KV is stored as FP4" describes the quantisation grid. The reference buffers are bf16. See
   `kv_cache_and_attention.md`.
