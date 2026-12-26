# Quantization storage formats and effective bits per weight

**Scope:** element and scale encodings, and the exact effective bits per weight (bpw) including
scales, for:
- OCP Microscaling (MXFP8 / MXFP6 / MXFP4 / MXINT8);
- NVIDIA NVFP4;
- scalar FP8 (E4M3 / E5M2);
- llama.cpp GGUF legacy, k-quant, i-quant and ternary block types, plus llama.cpp's MXFP4 and
  NVFP4 blocks.

Algorithms that choose the values are in `quantization_algorithms.md`.

**Sources verified on 2026-12-16.**

| Key | Source | Pin |
|---|---|---|
| OCP-MX | OCP Microscaling Formats (MX) Specification v1.0, Sep 2023, https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf | 16-page PDF; section and table numbers below |
| FP8 | Micikevicius et al., "FP8 Formats for Deep Learning", arXiv 2209.05433 | — |
| NVFP4-blog | NVIDIA Technical Blog, "Introducing NVFP4 for Efficient and Accurate Low-Precision Inference", https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/ (Jun 24 2025) | — |
| NVFP4-paper | NVIDIA, "Pretraining Large Language Models with NVFP4", arXiv 2509.25149, Appendix B | — |
| ggml | `ggml-org/llama.cpp` | @ `e24105dc935c74598eb405540d3b7b37a68df1c3` |

Within ggml: `ggml/src/ggml-common.h`, `ggml/src/ggml-quants.c`, `ggml/src/ggml-impl.h`,
`src/llama-quant.cpp`, `src/llama-graph.cpp`.

**General formula (OCP-MX §5.1).** A block of `k` elements with `d`-bit elements and a `w`-bit
shared scale costs `w + k·d` bits, so `bpw = d + w/k`.

The same arithmetic applies to every format below. Further levels of scale add their bits
divided by the number of weights they cover.

---

## 1. OCP Microscaling (MX) v1.0

### Concrete formats (§5.2, Table 1)
All have `k = 32` and an E8M0 scale with `w = 8`.

| Format | Element | d | bpw = d + 8/32 (INFERRED arithmetic) |
|---|---|---|---|
| MXFP8 | FP8 E5M2 or E4M3 | 8 | 8.25 |
| MXFP6 | FP6 E3M2 or E2M3 | 6 | 6.25 |
| MXFP4 | FP4 E2M1 | 4 | 4.25 |
| MXINT8 | INT8 (implicit scale 2⁻⁶) | 8 | 8.25 |

### Element encodings
| Type | Bias | Max normal | Min normal | Subnormals | Inf / NaN | Source |
|---|---|---|---|---|---|---|
| E4M3 | 7 | ±448 (`S.1111.110`) | 2⁻⁶ | min 2⁻⁹ | no Inf; NaN `S.1111.111` | §5.3.1 Table 2 |
| E5M2 | 15 | ±57,344 | 2⁻¹⁴ | min 2⁻¹⁶ | Inf `S.11111.00`; NaN | §5.3.1 Table 2 |
| E2M3 | 1 | ±7.5 | 1.0 | 0.125 … 0.875 | none | §5.3.2 Table 4 |
| E3M2 | 3 | ±28.0 | 0.25 | 0.0625 … 0.1875 | none | §5.3.2 Table 4 |
| E2M1 | 1 | ±6.0 | 1.0 | only 0.5 | none | §5.3.3 Table 5 |
| INT8 | implicit 2⁻⁶ | ±1 63/64 | 1/64 step | — | none | §5.3.4 Table 6 |

- **E2M1 representable magnitudes** (INFERRED from Table 5): {0, 0.5, 1, 1.5, 2, 3, 4, 6}.
  llama.cpp stores them doubled as integers, `kvalues_fp4 = {0,1,2,3,4,6,8,12, 0,−1,…,−12}`
  (`ggml-common.h:L1138-L1141`).
- **FP6 and FP4 conversion rules.** Round-to-nearest-even must be supported. Overflow must be
  able to saturate to the max magnitude. Values below the minimum subnormal go to zero
  (§5.3.2, §5.3.3).

### Scale encoding: E8M0 (§5.4.1, Table 7)
- Unsigned biased exponent, bias 127.
- Exponents −127…127; NaN = `0xFF`; no zero and no Inf.
- A NaN scale makes the whole block NaN (§5.1).

### Conversion (§6.3)
1. `X` = largest power of two ≤ `max|V_i|`, divided by the largest power of two representable in
   the element type.
2. `P_i = quantize(V_i / X)`, clamping normals that exceed the element max, with RNE.
- **FP4 consequence (INFERRED).** For E2M1 the largest power of two is 4, so
  `X = 2^{⌊log₂ amax⌋ − 2}` and `amax/X ∈ [4, 8)`. Any `|V_i|/X ∈ (6, 8)` is clamped to 6.
  The spec's minimal algorithm therefore clips the block maximum in up to ¼ of the binade.
- **ggml matches the spec.** `e = ⌊log₂ amax⌋ − 2 + 127` (`ggml-quants.c:L365`).
  `ggml_e8m0_to_fp32_half` returns `2^{e−128}` to compensate for the doubled `kvalues`
  (`ggml-impl.h:L530-L551`).

### Dot product (§6.1–6.2)
`Dot(A, B) = X^A·X^B·Σ P_i^A P_i^B` per block, summed over blocks. Internal precision is
implementation-defined.

---

## 2. NVFP4

### Definition
- **Format** (NVFP4-blog):
  - FP4 E2M1 elements;
  - one FP8 E4M3 scale per **16** values;
  - a second-level FP32 per-tensor scale.
- **Contrast with MXFP4** (NVFP4-blog). MXFP4 uses a power-of-two E8M0 scale per 32.
- **Rationale** (2509.25149, NVFP4 format description). The E4M3 block scale trades exponent range for mantissa bits.
- **Hardware table** (2509.25149 Table 1): MXFP8, MXFP6 and MXFP4 at block 32 with UE8M0;
  NVFP4 E2M1 with E4M3 at block 16.

### Two-level scaling (2509.25149 Appendix B)
- **Global encode scale** (Eq. 1): `s_enc = 6·448 / amax_x`, over the whole tensor. The decode
  scale `s_dec = 1/s_enc` is stored in FP32.
- **Block decode scale** (Eq. 2): `s_dec,b = amax_b / 6`.
- **Stored scale** (Eq. 3): `s_dec,b,e4m3 = e4m3(s_dec,b · s_enc)`.
  - Encode with `s_enc,b = 1/(fp32(s_dec,b,e4m3)·s_dec)`.
  - The goal of `s_enc` is to map the largest block scale to the E4M3 maximum (448).
- **Training recipe** (2509.25149 §4 "Training Methodology"). 16×16 2D block scaling for weights; 1×16 blocks for
  activations and gradients.

### Effective bpw (INFERRED arithmetic)
- **Per block:** `(16·4 + 8)/16 = 4.5` bpw. This matches the blog's statement of 4.5 bits per
  value.
- **Per tensor:** add `32/N` bits for an `N`-element tensor, which is negligible.
- **Versus MXFP4:** 4.25 bpw. NVFP4 costs 0.25 bpw more for finer, non-power-of-two scales.

---

## 3. Scalar FP8 (arXiv 2209.05433)

- **Encodings** (§3, Table 1): E4M3 and E5M2, identical to OCP-MX Table 2 above.
- **E4M3 range extension** (§3.1). E4M3 gives up Inf and keeps one NaN mantissa pattern. This
  adds the magnitudes 256, 288, …, 448 under exponent field `1111`, extending the range to 18
  binades.
- **Recommended use.** E4M3 for weights and activations, E5M2 for gradients (§3 intro).
- **Scaling.** Some networks need per-tensor scaling factors because FP8 dynamic range does not
  cover all tensors (§2; §4.3 "Per-tensor scaling factors").
- **bpw (INFERRED):**
  - 8 plus the scale overhead. With per-tensor FP32 scales that is about 8.0.
  - DeepSeek-style block-scaled FP8 depends on the block size; see `docs/kb/deepseek-v41/` for
    V4.1's layout.

---

## 4. GGUF / ggml block types (llama.cpp @ `e24105dc`)

Notes for the table:
- `QK_K = 256` (`ggml-common.h:L89`); `K_SCALE_SIZE = 12` (L90).
- bpw = `8·sizeof(block)/QK`, with `sizeof` taken from each struct's `static_assert` line.
  INFERRED arithmetic; it matches the "Effectively … bits per weight" comments where present.

### 4.1 Legacy, FP4 and ternary types
| Type | Lines | QK | Block contents | Bytes | bpw |
|---|---|---|---|---|---|
| Q4_0 | L197-L202 | 32 | fp16 `d` + 16 B nibbles | 18 | 4.5 |
| Q4_1 | L204-L215 | 32 | fp16 `d`, `m` + 16 B | 20 | 5.0 |
| Q5_0 | L232-L238 | 32 | fp16 `d` + 4 B high bits + 16 B | 22 | 5.5 |
| Q5_1 | L240-L252 | 32 | `d`, `m` + 4 B + 16 B | 24 | 6.0 |
| Q8_0 | L254-L259 | 32 | fp16 `d` + 32 × int8 | 34 | 8.5 |
| Q8_1 | L261-L272 | 32 | fp16 `d`, `s = d·Σq` + 32 B | 36 | 9.0 |
| Q1_0 | L183-L188 | 128 | fp16 `d` + 16 B | 18 | 1.125 |
| Q2_0 | L190-L195 | 64 | fp16 `d` + 16 B | 18 | 2.25 |
| MXFP4 | L217-L222 | 32 | uint8 E8M0 `e` + 16 B E2M1 | 17 | 4.25 |
| NVFP4 | L224-L230 | 64 | 4 × uint8 UE4M3 (one per 16) + 32 B E2M1 | 36 | 4.5 |
| TQ1_0 | L276-L284 | 256 | 48 B base-3 (5 trits/byte) + 4 B + fp16 | 54 | 1.6875 |
| TQ2_0 | L286-L291 | 256 | 64 B (2 bits/trit) + fp16 | 66 | 2.0625 |
| PTQ1_0 | L293-L300 | 128 | 24 B + 2 B + fp16 | 28 | 1.75 |

### 4.2 k-quants (super-block of 256)
| Type | Lines | Sub-blocks | Contents | Bytes | bpw |
|---|---|---|---|---|---|
| Q2_K | L305-L321 | 16 × 16 | 16 B 4-bit scale+min, 64 B quants, fp16 `d`, `dmin`; `x = a·q + b` | 84 | 2.625 |
| Q3_K | L323-L333 | 16 × 16 | 32 B high bits, 64 B low bits, 12 B 6-bit scales, fp16 `d` | 110 | 3.4375 |
| Q4_K | L335-L350 | 8 × 32 | fp16 `d`, `dmin`; 12 B 6-bit scales+mins; 128 B | 144 | 4.5 |
| Q5_K | L352-L368 | 8 × 32 | as Q4_K + 32 B high bits | 176 | 5.5 |
| Q6_K | L370-L380 | 16 × 16 | 128 B low 4 bits, 64 B high 2 bits, 16 × int8 scales, fp16 `d` | 210 | 6.5625 |
| Q8_K | L382-L388 | 16 × 16 sums | fp32 `d`, 256 B, 16 × int16 `bsums` (intermediate type for dot products) | 292 | 9.125 |

- **Q4_K dequantisation** (`ggml-quants.c:L1539-L1561`): `y = d·sc_j·q − dmin·m_j`, with 6-bit
  `sc_j` and `m_j` unpacked by `get_scale_min_k4` (L889-L896).
- **Q6_K dequantisation** (L1949+): `d·scale_j·(q − 32)` with int8 per-16 scales.
- **imatrix weighting.** With an importance matrix, `quantize_row_q4_K_impl` (L1563+) weights
  each element by `qw·sqrt(σ² + x²)`, else `av_x + |x|`, during scale search (L1583-L1589;
  `σ² = 2·Σx²/256`, L1580).

### 4.3 i-quants
| Type | Lines | Contents | Bytes / 256 | bpw |
|---|---|---|---|---|
| IQ1_S | L436-L442 | fp16 `d`, 32 B grid-index low bits, 8 × uint16 per 32 weights (3×3 index high bits, 3-bit scale, delta sign; dequant `ggml-quants.c:L2773-L2781`) | 50 | 1.5625 |
| IQ1_M | L444-L450 | 32 B + 16 B + 8 B scales (fp16 super-scale packed into scales; no separate `d`) | 56 | 1.75 |
| IQ2_XXS | L390-L397 | fp16 `d` + 32 × uint16 | 66 | 2.0625 |
| IQ2_XS | L399-L405 | fp16 `d` + 32 × uint16 + 8 B scales | 74 | 2.3125 |
| IQ2_S | L407-L414 | fp16 `d` + 64 B + 16 B | 82 | 2.5625 |
| IQ3_XXS | L416-L423 | fp16 `d` + 96 B | 98 | 3.0625 |
| IQ3_S | L425-L434 | fp16 `d` + 64 B qs + 8 B qh + 32 B signs + 4 B scales | 110 | 3.4375 |
| IQ4_XS | L466-L472 | fp16 `d` + uint16 `scales_h` + 4 B `scales_l` + 128 B | 136 | 4.25 |
| IQ4_NL | L459-L464 | per 32: fp16 `d` + 16 B (non-linear 16-level codebook) | 18 / 32 | 4.5 |

- **IQ2_XXS decode** (`ggml-quants.c:L2603-L2628`). Per 32 weights there are 64 bits:
  - 4 × 8-bit indices into `iq2xxs_grid` (256 entries of 8 values; `ggml-common.h:L572`);
  - 4 × 7-bit indices into `ksigns_iq2xs` (L525);
  - a 4-bit scale, with `db = d·(0.5 + s)·0.25`.
- **IQ4_NL / IQ4_XS levels.** Both use `kvalues_iq4nl = {−127, −104, −83, −65, −49, −35, −22,
  −10, 1, 13, 25, 38, 53, 69, 89, 113}` (`ggml-common.h:L1132-L1134`).
- **Grid sizes:**
  - `iq2xs_grid` 512 (L639), `iq2s_grid` 1024 (L770);
  - `iq3xxs_grid` 256 (L1029), `iq3s_grid` 512 (L1064);
  - `iq1s_grid` 2048 (L1143-L1147).

### 4.4 llama.cpp NVFP4 versus NVIDIA NVFP4 (code reading)
- **Reference quantizer, no per-tensor scale.**
  - `quantize_row_nvfp4_ref` (`ggml-quants.c:L381-L412`) sets each 16-element scale to
    `ue4m3(amax/6)` directly, with **no global scale**.
  - `quantize_nvfp4` calls this reference path (L2318-L2320).
- **Per-tensor scale only for pre-quantized checkpoints.**
  - The graph passes optional per-tensor weight and input scales to `ggml_mul_mat_ext`
    (`src/llama-graph.cpp:L1904-L1931`) and sets BF16 accumulation for NVFP4 (L1929-L1931).
  - The converter handles `weight_scale` and `input_scale` tensors of ModelOpt or
    compressed-tensors NVFP4 checkpoints (`conversion/base.py:L183-L186`, L378-L379).
  - INFERRED: the per-tensor scale exists only for checkpoints converted with these tensors.
- **UE4M3 decode** (`ggml-impl.h:L557-L571`). It returns `value·0.5` to match the doubled
  `kvalues`. Codes `0x00` and `0x7F` decode to 0.
- **UE4M3 encode** (`ggml_fp32_to_ue4m3`, L573+):
  - clamps to 448;
  - maps every input with exponent field ≥ 15 to `0x7E` (= 448);
  - TODOs note missing ties-to-even and "preserve finite values with exponent field 15".
- **INFERRED consequences.**
  - E4M3 represents 256…416 (FP8 §3.1), but this encoder rounds any scale in [256, 448] to 448.
  - Subnormal codes are `round(x·512)`, so any block scale `amax/6 < 1/1024` encodes to 0.
    A 16-element sub-block with `amax < 6/1024 ≈ 0.00586` then dequantizes to all zeros when no
    global scale is applied.
  - With a global scale (Eq. 1 of 2509.25149) the largest block scale maps to 448, and this
    underflow only affects blocks far below the tensor maximum.

---

## 5. Mixed recipes: why "Q4_K_M ≠ 4.5 bpw"

`src/llama-quant.cpp` @ `e24105dc`:
- **Base type.** The base type of `Q4_K_M` is `Q4_K` (L3180-L3181).
- **`use_more_bits(i, n)`** = `i < n/8 || i ≥ 7n/8 || (i − n/8) % 3 == 2` (L522-L524).
  - INFERRED: this selects exactly half of the layers for n ∈ {24, 32, 40, 48, 64, 80}, and
    30 of 61.
- **Q4_K_M upgrades:**
  - `attn_v` → Q6_K on `use_more_bits` layers (L661-L662);
  - `ffn_down` → Q6_K on `use_more_bits` layers (L702-L705).
- **Output tensor and tied embeddings** (L577-L598): Q6_K by default.
  - Q8_0 if the row length is not divisible by the block size, or for Falcon.
  - Q5_K for the IQ1/IQ2/IQ3_XXS ftypes.
  - Q8_0 for MXFP4_MOE.
- **`MXFP4_MOE` ftype** (L600-L607): expert tensors → MXFP4 (4.25 bpw); every other tensor → Q8_0
  (8.5 bpw).
- **INFERRED bpw.** File-level bpw is the parameter-weighted mean of the per-tensor bpw above. It
  must be computed from the actual tensor list, e.g. with `gguf` header inspection, not taken
  from the type name.

---

## 6. Common misstatements

- **"MXFP4 is 4 bits per weight."** It is 4.25 with the E8M0 scale (§5.1–5.2). ggml's
  `block_mxfp4` is 17 B per 32.
- **"NVFP4 uses block 32 like MXFP4."** NVFP4 uses 16-element blocks with E4M3 scales plus an FP32
  per-tensor scale (NVFP4-blog; 2509.25149 Appendix B).
  - ggml's `block_nvfp4` is a 64-element container of four 16-element sub-blocks
    (`ggml-common.h:L224-L230`). The container is 64, the scale block is 16.
- **"Every llama.cpp NVFP4 tensor carries a per-tensor FP32 scale."** Not in the block struct.
  It is a separate optional tensor (§4.4).
- **"OCP Table 5 has a typo: min subnormal = max subnormal."** It is not a typo. E2M1 has exactly
  one subnormal magnitude (0.5, encoding `S.00.1`), so both rows are the same.
- **"MX scale = amax / max_element."** The spec's minimal conversion uses power-of-two flooring
  divided by the element's largest power of two (§6.3), not `amax/6`. Values in (6X, 8X) clip.
  - Other conversion algorithms are allowed (§6.3, last paragraph).
- **"E4M3 follows IEEE special values."** OCP/2209.05433 E4M3 has no Inf and a single NaN
  mantissa pattern, which frees the 256…448 magnitudes; max is 448 (Table 2; 2209.05433 §3.1).
- **"Q4_K and IQ4_XS are both 4.5 bpw."** Q4_K is 4.5 (144 B/256). IQ4_XS is 4.25 (136 B/256).
  IQ4_NL is 4.5 (18 B/32).
- **"k-quant names give the file size."** See §5: `_M`/`_S`/`_L` variants mix types per tensor
  and per layer.

## 7. Applicability to routed-expert MoE checkpoints (INFERRED)

- Expert tensors usually dominate parameter count. File-level bpw is therefore close to the
  expert tensors' bpw: about 4.25 for `MXFP4_MOE`, even though non-expert tensors are Q8_0.
- **Native MXFP4-like experts** (E2M1 values with an E8M0 scale per 32), such as DeepSeek-V4.1's
  (`docs/kb/deepseek-v41/`), map onto `block_mxfp4` bit-for-bit only if the scale block runs along
  the same (input) dimension and the nibble order matches. That must be checked in the converter,
  not assumed.
- **Small expert matrices** make per-tensor overheads non-negligible: the NVFP4 FP32 scale, and
  AQLM-style codebooks (see `quantization_algorithms.md` §6).
