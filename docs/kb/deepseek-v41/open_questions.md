# Open questions, discrepancies and items needing other sources

Revision: `1589ebaad349c28fa53ee02584ff0b48c1728522`.
- Each item says what is known, with a citation, and what is not.
- The items are ordered roughly by impact on compression and inference work.
- "tech report p.N L…" citations follow the form defined in `papers_and_reports.md`.

## A. Unresolved by the available code

1. **Speculative decoding loop and acceptance rule: not in the reference code.**
   - What the code says:
     - `forward_spec` is never called outside the self-test (`inference/model.py:L129-L130`,
       `inference/model.py:L1306-L1312`).
     - `generate.py` is plain AR sampling (`inference/generate.py:L68-L79`; `inference/README.md:L6-L7`).
   - What the tech report and the DSpark paper say: the confidence head "predicts per-position
     conditional acceptance probabilities", which are combined into prefix survival probabilities and,
     with profiled engine throughput curves, used to choose the verification length per request (tech
     report pp.13-14 L657-L670; arXiv 2607.05147 abstract). vLLM's production config uses
     `"rejection_sample_method":"block"` with adaptive verification (`vllm.md` §2).
   - Still unknown:
     - the exact verifier algorithm DeepSeek uses (it is not in the released code)
     - whether the `confidence` scalar (`inference/model.py:L1157-L1158`, no sigmoid) is a logit
     - how verification is batched (the main decode path handles only S = 1:
       `inference/model.py:L718-L720`, `inference/model.py:L476-L480`)
2. **Vision, image processor and prompt encoding code: not reviewed in the internals files.**
   - They are part of the pinned revision (`inference/vision.py`, `inference/image_processor.py`,
     `encoding/encoding.py`; oids in `flash_vs_1214.md` §2). They are imported at
     `inference/model.py:L11`, `inference/model.py:L21` and `inference/generate.py:L17-L26`.
   - `vision.py` confirms the shape readings in `text_only_and_removal.md` §1. The prompt encoder is
     covered in `prompt_encoding_and_tools.md`. `image_processor.py` (including `max_wh_ratio`
     handling) is not reviewed.
   - `convert.py` special-cases `ape` (`inference/convert.py:L117`), but no `ape` tensor exists.
     INFERRED: a leftover from CSA, whose compressor used an absolute positional embedding that CSA2
     removed (tech report p.10 L481-L486).
3. **Hyper-connection `pre` lag.**
   - Each sublayer's `pre` comes from the *previous* sublayer's input stream
     (`inference/model.py:L916`, `inference/model.py:L978-L996`). The docstring calls this deliberate.
   - Explained by the tech report's "Single-Pass mHC" (tech report pp.12-13 L584-L636). The shift lets
     Mega-mHC fuse the residual update, input mixing and coefficient prediction in one pass, and "this
     shift incurs negligible performance degradation". Pre-training kept the multi-kernel
     implementation; whether training applied the shift itself is not stated unambiguously.
4. **Window / compressed overlap.**
   - Nothing excludes the last 128 tokens, or their compressed latents, from the indexer's top-k
     (`inference/model.py:L562-L581`). A recent token can be attended twice, through two different
     projections.
   - Unknown: whether this matches training or is an artefact of the reference.
5. **YaRN without attention-temperature correction.**
   - Softmax scale = 512^{−1/2} with no `mscale` (`inference/model.py:L652`). YaRN is applied with
     factor 16 (`inference/model.py:L376-L386`).
   - Unknown: whether training or long-context evaluation applied an mscale. The tech report does not
     mention YaRN or mscale. This matters for anyone porting to a runtime whose YaRN implementation
     adds mscale by default.
6. **RoPE table per layer, not per KV type.**
   - The comment says "Compressed KV rotates at its own theta" (`inference/model.py:L85-L86`), but the
     code gives the *whole* layer (queries, window KV, compressed KV, index q/k) θ = 160000 + YaRN
     whenever `compress_ratio > 0` (`inference/model.py:L681-L699`).
   - Code and comment differ in emphasis. The code is authoritative for the inference behaviour.
7. **Comment vs config: sharing granularity.**
   - The `ModelArgs` comment says "layers sharing a ratio also share one compressed KV and one indexer,
     produced by the first" (`inference/model.py:L82`).
   - With the released config, the ratio-2 layers 2–19 share in 3 groups (sources 2, 8, 14), and the
     ratio-1 layers 20–39 use 5 index groups (20, 24, 28, 32, 36) (`config.json:kv_source_layer_ids`,
     `config.json:index_source_layer_ids`). This is the tech report's layout (tech report pp.21-22
     L1093-L1104).
   - The comment describes the self-test defaults, not the release.
8. **Compressed-entry position = first token of the group** (`inference/model.py:L753-L758`). Unknown
   whether training used the same convention (vs centre or last token). It is consistent within this
   code.
9. **Production KV storage format.**
   - The reference stores KV as bf16 that holds quantise-dequantised FP8/FP4 values
     (`inference/model.py:L664-L680`, `inference/model.py:L708`, `inference/model.py:L761`).
   - The tech report states the packed figure: FP4 main-KV caching gives a global KV footprint of
     890 bytes per token (tech report p.1 L17-L19). The RoPE and non-RoPE parts share the E2M1 +
     E4M3-per-16 format, quantised after RoPE, and SWA KV stays FP8 (tech report §2.4.4, p.14
     L678-L706).
   - This matches the (Q) arithmetic in `kv_cache_and_attention.md` §5. Only the reference's bf16
     buffers differ.
10. **Indexer level-2 cost.**
    - The reference scores all positions and then masks to candidates (`inference/model.py:L557`,
      `inference/model.py:L576`).
    - Per the tech report's Hierarchical Sparse Indexer, deeper indexers score only the candidate pool,
      at constant per-query cost, identically in training and inference (tech report pp.11-12
      L548-L566). The reference's full-then-mask scoring is a simplification. This changes the
      long-context index compute by about 5× for the layer 20–39 group, ≈ 2.5× over all index layers
      (`kv_cache_and_attention.md` §3).
11. **`gate_temp`** defaults to 1.0 and appears in neither config (`inference/model.py:L67`). Assumed
    1.0 for this release. Unknown whether any variant uses another value.
12. **`bias_vl` / `noaux_tc_for_vl`** (`inference/model.py:L796`). The training semantics of a separate
    image-token balancing bias are unknown. It is irrelevant for text-only.
13. **Hash routing names in `convert.py`** (`tid2eid`, `tie2eid`; `inference/convert.py:L117`).
    - No such tensors here, and no hash-routing code.
    - Unknown: which checkpoint family uses them. It could matter if a sibling model (e.g. a non-Flash
      V4.1) has hash-routed layers.
14. **`cast_e2m1fn_to_e4m3fn` "losslessly"** (`inference/convert.py:L18-L21`).
    - **INFERRED**: exact only if the per-row E8M0 scales within each 32×32 block span ≤ 2^14. The scale
      distribution of the released experts was not checked. That needs the weights; header-only data is
      insufficient.
15. **Hash reproducibility.**
    - The Engram addressing depends on the `tokenizers` normaliser behaviour and on NumPy's
      `default_rng` stream (`inference/engram.py:L24-L61`, `inference/engram.py:L75-L81`).
    - Neither package is pinned (`inference/requirements.txt:L3`, `inference/requirements.txt:L5`). A
      drift would silently mis-address the 189 GiB tables, except for the vocab-size assertion.
16. **The `sparse_attn` shared-memory budget on consumer GPUs (INFERRED).**
    - At TP = 1 with 64 heads, q, o and a KV tile are about 192 KiB of shared memory
      (`inference/kernel.py:L336-L339`).
    - Unverified whether TileLang fits this on non-datacenter GPUs. It matters for single-GPU ports.
17. **Engram's quality contribution.**
    - No ablation is possible from the code. Engram is always on in the main path
      (`inference/model.py:L1265-L1266`).
    - No public source gives a quality delta for removing it from this checkpoint.
18. **The DSpark noise token 128799** (`config.json:dspark_noise_token_id`). In `tokenizer.json` @1589eba it
    is `<｜System｜>` (and 129264 is `<｜deepseek_image｜>`). Why DSpark reuses the System token as
    its draft placeholder is unknown.
19. **Long-context feasibility of the reference.**
    - Default `max_seq_len` is 4096 (`inference/model.py:L52`), 65,536 in interactive mode
      (`inference/generate.py:L126-L128`).
    - Prefill materialises the [S, 32, S/r] index scores (`inference/model.py:L557`).
    - Reaching 1M context needs a different engine. Its numerics (top-k ties in the bf16 index scores,
      FP4 KV) may not match the reference exactly.
20. **CED prefill in the reference.** The reference runs all 40 layers over every prompt token
    (`inference/model.py:L1264-L1270`). The tech report's Decoder SWA Bounded Replay runs the decoder
    only over the last n_win prompt tokens and is approximate by design (tech report p.20
    L1011-L1028). The quality gap between the exact reference prefill and bounded replay is reported
    only qualitatively ("negligible impact"); no number is published.

## B. Tightenings of `docs/architecture/deepseek_v41_flash_1214.md`

None of the doc's numbers is contradicted by these sources. The following tightenings were applied
to the doc on 2026-12-16 (KB 1.1.0), together with the CED split (`text_only_and_removal.md` §3):

1. **"KV is stored as FP4 latents with an E4M3 scale per 16."** This is the tech report's production
   format, 890 B/token (tech report p.1 L17-L19, p.14 L678-L706). The reference allocates bf16 buffers
   on that grid (3,200 B/token). The doc now cites the report for the 890 B/token figure.
2. **"Lightning-style indexer."** The term appears neither in the code nor in the tech report. The code
   says the names "match DeepSeek-V3.2-Exp" (`inference/model.py:L94`). The mechanism matches: ReLU
   per-head scores weighted by a learned per-token head weight (`inference/model.py:L556-L558`). The
   doc now says "DeepSeek-V3.2-Exp-style indexer".
3. **"Context 1,048,576 tokens (YaRN ×16 from 65,536)."** YaRN applies only to layers 2–39, which use
   θ = 160,000 (`config.json:compress_rope_theta`). Layers 0–1 and the DSpark stages use plain RoPE
   θ = 10,000 (`inference/model.py:L681-L699`).
4. **"DSpark reads the attention inputs of layers 37–39."** It reads the **block-input hc stream
   averaged over the 4 copies** (`h.mean(dim=2)`, `inference/model.py:L1269`), not the pre-mixed,
   normed attention input. The doc inherited the code comment's wording (`inference/model.py:L1267`).
5. **"Backbone without Engram, DSpark or vision: 551.9B params."** This holds only if the 0.31B Engram
   *projections* are kept: 551.88B kept vs 551.57B dropped (`numerics_and_checkpoint.md` §6).
6. **"plus 43 sliding-window rings of 128 × 512 B."** It excludes the 16 B of E8M0 scales per entry:
   528 B/entry packed, 1,024 B in the reference. 3 of the 43 rings exist only when DSpark is used.
7. **"Modality: Text + vision (ViT tower 0.49B params)."** The 0.49B is ViT 0.41B + aligner 0.073B +
   delimiters (`tensors.json`).
8. **"dense ≈ 8.5 GB" per decoded token.** This matches the *stored* dtypes. The reference
   implementation reads about 2.7 GB more: `wo_a` dequantised to bf16 by `convert.py`
   (`inference/convert.py:L157-L173`) and the head held in fp32 (`inference/model.py:L1008`).
9. **The converted TP checkpoint is 476.58 GiB, not 475.24**, because of bf16 `wo_a`. With
   `--expert-dtype fp8` it is 720.33 GiB (`numerics_and_checkpoint.md` §5).
10. Claims in the doc that the reference code alone cannot verify, now checked in other KB files:
    - vLLM ≥ 0.31 (`vllm.md` §1), SGLang, llama.cpp `deepseek41` with Engram and DSpark, and the
      upstream mlx-lm Engram refusal (`sglang_llamacpp_mlx.md`): verified at the pinned commits.
    - "1017 and 1214 config.json identical": verified, blob oid 09917a91 in all three HF trees
      (`flash_vs_1214.md` §3).
    - The 2026-12-14 date: verified, commit 1589ebaa at 2026-12-14 15:00 (`flash_vs_1214.md` §1).
    - "transformers 5.27.1 registers `deepseek_v4` but not `deepseek_v41`": the KB checked transformers
      1d95f4f0 (5.28.0.dev0), which has only `deepseek_v4` (`sglang_llamacpp_mlx.md` §4). Release
      5.27.1 itself was not inspected.
    - "mlx-serve (third-party)": not covered by the KB.

## C. Things that need the paper or other sources

- The tech report now gives the design rationale for:
  - the hyper-connection lag (Single-Pass mHC, tech report pp.12-13 L584-L636)
  - the ratio-2 vs ratio-1 layer split (CED encoder vs decoder, tech report p.9 L379-L413, and the
    CSA2 mode layout, pp.21-22 L1093-L1104)
  - the two-level indexer (Hierarchical Sparse Indexer, tech report pp.11-12 L548-L583)
  - Engram's configuration (tech report p.13 L638-L655)
- Still needing the DSpark paper body (only its abstract was read):
  - the noise-token block prediction
  - the Markov head
  - the confidence target
  - the expected acceptance length
- No source reports quality robustness of this checkpoint to expert pruning, lower k (the
  routed-mass invariant is 1.5; `routing_math.md` §6), or KV or Engram quantisation below the
  shipped formats.
- The CLAUDE.md fact "stock `transformers` does not support `deepseek_v41`" is consistent with the
  transformers check in `sglang_llamacpp_mlx.md` §4. Note that the checkpoint's tensor names are
  already in the inference naming (`layers.N.attn…`; a rename simulation changed 0 of 96,085,
  `numerics_and_checkpoint.md` §5). Any transformers port needs its own key mapping.
