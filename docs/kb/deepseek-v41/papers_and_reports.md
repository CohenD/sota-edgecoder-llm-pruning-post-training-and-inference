# Papers and reports: DeepSeek-V4.1-Flash and its components

## Method
- arXiv metadata: export API `http://export.arxiv.org/api/query?id_list=...`.
- Abstract pages: `https://arxiv.org/abs/<id>`.
- All fetched 2026-12-16. Author counts are the number of `<author>` entries in the API response.
- Tech report: `DeepSeek_V41_Tech_Report.pdf`, downloaded from
  https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/DeepSeek_V41_Tech_Report.pdf
  - LFS sha256 `ba68e2e40408125ae6d2f63a9a241b61c73910691c74ec1a2a7023c851eac08d`, matching the HF
    tree API
  - 1,809,802 B, 51 pages, A4
  - pdfTeX CreationDate 2026-09-10 05:49:49 UTC
  - **Citation form used across this KB: `tech report p.N L<a>-L<b>`.** p.N is the 1-based PDF page
    (it equals the printed page number). L<a>-L<b> are line numbers of the text extracted from this
    PDF (sha256 above) with `pdftotext -layout` (poppler 24.02.0); the extraction is deterministic and
    is not published. A range that crosses a page break is written `pp.N-M`.

## 1. Verification of the four candidate arXiv ids

| arXiv id | Verdict | Title (exact) | First author / authorship | Dates | Categories |
|---|---|---|---|---|---|
| **2609.19969** (v1) | **VERIFIED** | DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression | DeepSeek-AI (corporate first author; 593 author entries) | submitted 2026-09-17 (v1 only) | cs.CL |
| **2607.05147** (v1) | **VERIFIED** | DSpark: Confidence-Scheduled Speculative Decoding with Semi-Autoregressive Generation | Xin Cheng et al. (33 authors; second: Xingkai Yu) | 2026-07-06 | cs.AI, cs.CL |
| **2601.07372** (v2) | **VERIFIED** | Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models | Xin Cheng et al. (21 authors; second: Rui Tian) | v1 2026-01-12; v2 2026-07-12 | cs.CL, cs.AI |
| **2512.24880** (v2) | **VERIFIED** | mHC: Manifold-Constrained Hyper-Connections | Zhenda Xie et al. (20 authors; second: Yixuan Wei) | v1 2025-12-31; v2 2026-01-05 | cs.CL, cs.AI, cs.LG |

URLs: https://arxiv.org/abs/2609.19969, https://arxiv.org/abs/2607.05147,
https://arxiv.org/abs/2601.07372, https://arxiv.org/abs/2512.24880.

None of the four ids was rejected.

### Architecture claims per paper (from the arXiv abstracts)

- **2609.19969, the V4.1-Flash tech report:**
  - "multimodal Mixture-of-Experts (MoE) model with 552B backbone parameters", contexts up to one
    million tokens
  - Causal Encoder-Decoder (CED): "activates 16B parameters per token during decode but only 8B
    parameters during prefill"
  - "cross-layer KV cache reuse in Compressed Sparse Attention 2 (CSA2) with FP4 KV caching"
  - global KV "890 bytes per token, roughly 1/4" of DeepSeek-V4-Flash
  - SWA Bounded Replay cuts the persistent KV to "roughly 1/8"
  - 45T-token multimodal pre-training
  - The abstract and title are word-for-word the same as the PDF's (tech report p.1 L1-L26). The model
    card citation uses the same title
    (https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/README.md#L92).
  - The tech report PDF does **not** cite its own arXiv id. 2609.19969 does not appear in
    the extracted text, which is consistent with the PDF predating submission (created 2026-09-10, arXiv
    submission 2026-09-17).
  - Byte equality between the HF PDF and the arXiv PDF was not checked; the arXiv PDF was not
    downloaded.
- **2607.05147, DSpark:**
  - "semi-autoregressive architecture, coupling a parallel backbone with a lightweight sequential
    module"
  - "confidence-scheduled verification" based on "estimated prefix survival probabilities and
    engine-specific throughput profiles"
  - In DeepSeek-V4 production it gives a 60 to 85 percent faster per-user generation speed than the
    MTP-1 baseline "at matched throughput levels".
- **2601.07372, Engram / conditional memory:**
  - "Engram, a module that modernizes classic N-gram embedding for O(1) lookup"
  - a U-shaped scaling law for allocating sparsity between MoE and Engram
  - Engram scaled to 27B in the paper
  - "deterministic addressing enables runtime prefetching from host memory, incurring negligible
    overhead". This is relevant to consumer offload.
- **2512.24880, mHC:** "projects the residual connection space of HC onto a specific manifold to
  restore the identity mapping property", with infrastructure optimizations.

## 2. Related ids cited by the tech report (verified to resolve)

| id | Title | Where cited (tech report) |
|---|---|---|
| 2606.19348 (v1) | DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence (DeepSeek-AI; 319 authors) | p.39 L2135-L2136 |
| 2512.02556 (v1) | DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models | p.39 L2132 |
| 2603.12201 | IndexCache: Accelerating Sparse Attention via Cross-Layer Index Reuse | p.38 L2074 |
| 2602.03560 | HySparse: A Hybrid Sparse Attention Architecture with Oracle Token Selection and KV Cache Sharing | p.40 L2169 |
| 2603.28458 (v5) | HISA: Efficient Hierarchical Indexing for Fine-Grained Sparse Attention | p.44 L2378 |
| 2607.05147 | DSpark | p.38 L2099-L2101 |
| 2601.07372 | Engram | pp.38-39 L2103-L2109 |
| 2512.24880 | mHC | p.43 L2366-L2368 |

**Anomaly (unexplained):** the arXiv API gives `published 2026-04-26T14:49:33Z` for 2606.19348v1,
but arXiv ids encode the submission year and month, so 2606 implies June 2026. The HF repo
`deepseek-ai/DeepSeek-V4-Flash` carries the tag `arxiv:2606.19348` (HF API @
60d8d70770c6776ff598c94bb586a859a38244f1). Cite the id, and do not rely on the published date
until this is explained.

The V4 abstract claims (2606.19348): V4-Pro 1.6T (49B active), V4-Flash 284B (13B active), hybrid
CSA + HCA attention, mHC, the Muon optimizer, more than 32T tokens.

## 3. Official tech report: section map

| Section | Page / lines | Content (as claimed) |
|---|---|---|
| Abstract | p.1 L1-L26 | as on arXiv |
| §2.1 overall | pp.7-8 L309-L343 | 40 layers = 20 encoder + 20 decoder; the first two layers are SWA-only; 552B backbone + 196B Engram |
| §2.2 Causal Encoder-Decoder (CED) | p.9 L379-L413 | YoCo-inspired; decoder global KV projected from the hidden state of layer L/2; SWA stays layer-wise; Decoder SWA Bounded Replay; prefill O(NL) → ≈ O(NL/2) |
| §2.3 CSA2 | pp.9-11 L416-L547 | Full / Reindex / Reuse modes; cross-layer KV and indexer-K sharing; with CED, the decoder's Full-mode layer computes global KV from the last encoder layer's hidden state (L544-L546) |
| §2.3.2 Hierarchical Sparse Indexer | pp.11-12 L548-L583 | candidate pool from the first decoder indexing layer |
| §2.4.1 Single-Pass mHC | pp.12-13 L584-L636 | the Mega-mHC kernel |
| §2.4.2 Engram | p.13 L638-L655 | 196B params in two modules (layers 1 and 14); n-gram sizes {2,3,4}; 8 heads; prime-sized tables of about 16M entries; FP8 storage; no short conv; host-memory prefetch over RDMA |
| §2.4.3 DSpark | pp.13-14 L657-L676 | 3 blocks, SWA 128, 5 draft positions, Markov head, confidence head; trained after pre-training with the backbone frozen; **replaces MTP** |
| §2.4.4 FP4 KV | p.14 L678-L706 | main KV in FP4 (E2M1 values, E4M3 scale per 16 channels, i.e. NVFP4 without the global scale); SWA KV stays FP8; MXFP4 indexer keys |
| §3.2 infrastructure | pp.18-20 L929-L1028 | kernels FlashMLA, DeepGEMM (Mega-Gate / Mega-mHC / Mega-MoE), TileKernels, DeepSelect; EPD disaggregation; SWA KV in a host-DRAM pool; Encoder and Decoder SWA Bounded Replay (§3.2.2, p.20 L990-L1028) |
| §4.2.1 model setup | pp.21-22 L1088-L1120 | 40 layers, d = 5120, 20 + 20 CED; layers 0–1 SWA only; encoder CSA2 m = 2 in 3 groups of 6 (Full + 5 Reuse); decoder m = 1 in 5 groups of 4 (Full or Reindex + 3 Reuse); indexer 32 × 128, top-512; 2,048 candidate blocks × 8; 1 shared + 384 routed experts, 6 active; hc expansion 4, 20 Sinkhorn iterations; vision 32 layers × 1024; "8B activated per token during prefill and 16B during decode" |
| §5.1.4 reasoning effort | pp.29-30 L1540-L1600 (prompt at p.29 L1548) | prompt "Reasoning Effort: {effort} (range 1–100; higher values request more thorough reasoning)" |
| §5.3.3 API tiers | p.34 L1829-L1830 | "low, high, and max correspond to effort values of 50, 75, and 100" |
| References | p.38 L2055 onward | see section 2 |

Note: the report's effort-prompt wording differs from the wording in encoding.py. Use the
encoding.py string (prompt_encoding_and_tools.md section 4).

## 4. Other documents

- Engram serving notes in vLLM: https://github.com/vllm-project/vllm/blob/b66b8efad5f0020a9df0249ab1fff420c6dfc2a9/docs/features/engram.md#L1-L110
- A vLLM recipe guide is embedded in the recipe YAML (vllm.md). Its effort table contradicts the
  code.
- Flash model card evaluation section:
  https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/README.md#L109-L147
  - `evaluation/README.md` and `evaluation/dsh-minimal.patch` exist only in the Flash repo. They
    were not reviewed here.

## Open questions
- The 2606.19348 id/date mismatch.
- Whether the arXiv 2609.19969 PDF equals the HF PDF (sha256 ba68e2e4...).
- No separate paper for CSA2 or CED was found. They appear only in the V4.1 report.
