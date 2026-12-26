# DeepSeek-V4.1-Flash-1214: verified architecture and memory inventory

Status: **verified 2026-12-16** from the checkpoint itself, not from model cards or earlier DeepSeek
versions. Sources: `config.json`, `inference/config.json`, `inference/model.py`, `inference/engram.py`,
and the safetensors headers of all 48 shards, fetched by HTTP range request with
`edgecoder.arch.inventory` (no weights downloaded). The layer organisation (CED) and the production
KV format are additionally cited from the V4.1 tech report (`DeepSeek_V41_Tech_Report.pdf` in HF
`deepseek-ai/DeepSeek-V4.1-Flash`@`314113f8`, sha256 `ba68e2e4…eac08d`; "p.N L…" = PDF page and line
of its `pdftotext -layout` text). File:line citations for every row: `docs/kb/deepseek-v41/`.

| Item | Value |
|---|---|
| Repo / revision | `deepseek-ai/DeepSeek-V4.1-Flash-1214` @ `1589ebaad349c28fa53ee02584ff0b48c1728522` (2026-12-14) |
| License | MIT (repository and weights) |
| Lineage | Upgrade of DeepSeek-V4.1-Flash and -1017. The 1017 and 1214 `config.json` files are identical, but the weights differ. |
| Modality | Text + vision (0.49B params: ViT 0.41B + aligner 0.073B + 3 image-delimiter vectors; droppable for coding) |
| Stock runtimes | vLLM ≥ 0.31, SGLang main, llama.cpp (`deepseek41` GGUF arch, with Engram and DSpark), mlx-serve (third-party). transformers 5.27.1 registers `deepseek_v4` but **not** `deepseek_v41` (also absent at transformers `1d95f4f0`, 5.28.0.dev0). Upstream mlx-lm refuses checkpoints that have Engram layers. |

## Backbone

| Component | Value |
|---|---|
| Layers / hidden | 40 / 5120 |
| Layer organisation | **Causal Encoder-Decoder (CED)** in the tech report's terms (p.9 L379-L413): layers 0–19 are the causal encoder, layers 20–39 the decoder. It is one causal stack with no cross-attention (`DeepseekV41ForCausalLM`). The decoder's long-range KV is projected once, by layer 20, from its attention input, i.e. the residual stream after layer 19, the last encoder layer (`inference/model.py:L461-L462`, `L740-L764`; tech report p.11 L544-L546). Layers 21–39 reuse that cache; every layer still computes its own sliding-window KV. |
| Routed experts | 384 per layer, **top-6**, SwiGLU, intermediate 2304 (35.39M params each) |
| Shared experts | 1 per layer (FP8) |
| Router | `sqrtsoftplus` scores; aux-loss-free bias (`noaux_tc`) used **only for selection**; weights from unbiased scores, renormalized over the top-6, × `routed_scaling_factor` 1.5; separate bias for image tokens |
| Residual stream | Hyper-connections: 4 parallel copies (`hc_mult=4`), Sinkhorn-normalized mixing (20 iterations) |
| Attention | Single 512-d KV latent (MQA-like), 64 query heads, low-rank Q (1280) and grouped low-rank O (8 groups × 1024); every layer has a 128-token sliding window |
| Long-range KV | **Only 4 layers produce long-range KV**: layers 2, 8 and 14 (2:1 compressed) and layer 20 (1:1). All other layers reuse their source's cache (layers 3–19 the most recent of 2, 8, 14; layers 21–39 layer 20). Production stores this KV as FP4 E2M1 with an E4M3 scale per 16, RoPE part included: 890 B/token (tech report p.1 L17-L19, p.14 L678-L706). The reference implementation holds it in bf16 buffers on that FP4 grid. |
| Sparse selection | DeepSeek-V3.2-Exp-style indexer (32 heads × 128-d, FP4; ReLU head scores weighted per token; `inference/model.py:L94`, `L556-L558`) picks the top-512 compressed positions per query. Layer 20 pre-selects 2048 candidate blocks of 8, which the later index layers 24, 28, 32 and 36 score within (the tech report's Hierarchical Sparse Indexer, pp.11-12 L548-L566). |
| Context | 1,048,576 tokens (YaRN ×16 from 65,536, with θ = 160,000, in layers 2–39 only; layers 0–1 and the DSpark stages use plain RoPE θ = 10,000; no YaRN mscale term, softmax scale 512^−1/2) |
| Engram | Layers 1 and 14. N-gram (2–4) hash lookups over a normalized 99,092-token vocabulary, 8 heads → 24 rows/token/layer from tables of 384M rows × 256 dims (FP8). The result is gated into the residual stream. Hash ids depend only on token ids, so lookups can be issued before the layer runs. |
| DSpark draft head | 3 stages stored as `mtp.*`. It reads the block-input residual stream of layers 37–39 (mean over the 4 hc copies, `inference/model.py:L1269`) and drafts a **block of 5 tokens in one pass** (noise-token placeholders), then applies a low-rank (256) Markov correction and a confidence head. **Each stage is itself an MoE: 128 experts, top-3.** The official repo implements only the forward pass, not the speculation loop. |

## Exact storage inventory (native precision)

Effective bits include block-scale overhead.

| Group | Params | Stored as | GiB | Share |
|---|---|---|---|---|
| Routed experts (40 × 384) | 543.58B | MXFP4 (E2M1 + E8M0 per 32 → 4.25 b) | 268.95 | 56.6% |
| Engram tables (2 × 384M × 256) | 196.61B | FP8 E4M3 + E8M0 per 32 (8.25 b) | 188.83 | 39.7% |
| DSpark routed experts (3 × 128) | 13.59B | MXFP4 | 6.72 | 1.4% |
| Attention (40 layers) | 5.06B | FP8 (32×32 blocks) | 4.72 | 1.0% |
| Shared experts | 1.42B | FP8 | 1.32 | 0.3% |
| Embedding / LM head | 0.66B / 0.66B | BF16 | 1.23 / 1.23 | 0.5% |
| Vision tower + aligner | 0.49B | BF16 | 0.90 | 0.2% |
| DSpark dense parts | 0.64B | FP8 / BF16 | 0.66 | 0.1% |
| Engram projections, router, hyper-connections, indexer, compressor, norms | 0.50B | mixed | 0.66 | 0.1% |
| **Total** | **763.2B** | | **475.24** (510.3 GB) | |

- **Backbone without Engram, DSpark or vision:** 551.9B params, keeping the 0.31B Engram projections
  (551.6B without them). The tech report's "552B backbone parameters" matches.
- **Converted reference checkpoint:** `inference/convert.py` dequantizes `wo_a` to BF16, so the
  converted TP checkpoint is 476.58 GiB; with `--expert-dtype fp8` it is 720.33 GiB.
- **Bytes per routed expert:** 18,800,640 B (17.93 MiB).
- **One resident expert slot across all 40 layers:** 0.70 GiB at native precision.

## Derived quantities used by the feasibility model

These are arithmetic on the facts above, not measurements.

- **Active parameters per decoded token:** ≈ 16.1B (the tech report states 16B during decode and 8B during prefill under CED, p.1 L14-L15). That is 8.49B routed (6 × 40 × 35.39M) plus ≈ 7.6B dense: attention 5.06B, shared experts 1.42B, LM head 0.66B, Engram projections 0.31B, plus router and other small parts.
- **Bytes read per decoded token at native precision (batch 1):**
  - dense ≈ 8.5 GB at the stored dtypes (the reference implementation reads ≈ 2.7 GB more: BF16 `wo_a` after conversion and the LM head held in fp32)
  - routed experts ≈ 4.5 GB
- **Long-range KV cache:**
  - native FP4 storage ≈ **890 B/token**, the figure the tech report states (p.1 L17-L19) (≈ 0.43 GiB at 512K, 0.87 GiB at 1M per sequence)
  - BF16 storage, as in the reference implementation ≈ 3.2 KB/token
  - plus one 128-entry sliding-window ring per layer: 40 rings, 43 when DSpark is used. An entry is 528 B packed (512 FP8 values + 16 E8M0 scale bytes), 1,024 B in the reference.
- **Engram traffic per token:** 48 row fetches of 264 B (2 layers × 24). The tables themselves are 188.8 GiB.
- **Memory budget:** with Engram in RAM, the native checkpoint cannot fit in 256 GB under any expert residency. With Engram on SSD, at most ≈ 287 native-MXFP4 experts per layer (≈ 75%) fit a 224 GiB GPU-wired budget at 512K context. **Superseded (2026-12-20):** this bound has no safety margin, prefill workspace or Engram row cache; with those included the comfortable bound is lower. Treat ≈ 287 as an upper limit, not a target.

## Reproduce

```bash
python -m edgecoder.arch.inventory deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --revision 1589ebaad349c28fa53ee02584ff0b48c1728522 --out artifacts/dsv41_1214_inventory.json
```

The derived numbers are encoded in `configs/models/deepseek_v41_flash_1214.yaml` and checked by `tests/test_feasibility.py`.
