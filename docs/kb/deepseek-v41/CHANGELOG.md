# Changelog: DeepSeek-V4.1 KB

## 1.3.0 (2026-12-20)
- `routing_math.md` §7 (new): the complete set of expert-indexed tensors, from a header scan of all
  48 shards at `1589ebaa`:
  - 6 tensors per routed expert
  - `gate.weight`, `gate.bias` and `gate.bias_vl` as the only other expert-indexed tensors
  - the single `n_routed_experts` in the reference config path (`inference/model.py:L63`,
    `L142-L149`, `L800-L809`, `L862-L885`; `inference/convert.py:L67-L77`)
  - the ascending-id fp32 accumulation order (`inference/model.py:L896-L902`)

  Used by `src/edgecoder/flagship/prune_checkpoint.py` (`docs/methods/v41_expert_pruning_build.md`).

## 1.2.0 (2026-12-17)
Checkpoint revision unchanged (`1589ebaad349c28fa53ee02584ff0b48c1728522`); `config.json` and
`inference/*.py` re-fetched at the pinned revision (no change needed to any code citation).

Corrections:
1. `sglang_llamacpp_mlx.md` §5: "None is a 1214 NVFP4 build" was wrong.
   `LibertAIDAI/DeepSeek-V4.1-Flash-1214-NVFP4` @ 9f00b9b97b1f611a0024882cdcc941186a6a00e6 was created
   2026-12-14 (HF API).

Additions:
1. `sglang_llamacpp_mlx.md` §5.1: 23 derivative repositories (GGUF, MLX, NVFP4, MXFP4, REAP prunes)
   with pinned revisions, creation dates, sizes, card licenses and base models (HF API, 2026-12-17).
2. `numerics_and_checkpoint.md` §1: shard placement per layer and the byte layout of routed experts
   inside a layer shard (scales region, then weights region; experts in string order of the index),
   from `index.json` and the header of shard 5.

## 1.1.0 (2026-12-16)
First published version of the 15 reference files, plus `README.md`. Checkpoint revision unchanged
(`1589ebaad349c28fa53ee02584ff0b48c1728522`); no re-diff of `config.json` / `inference/` was needed.

Independent verification: **448 claims checked, 435 confirmed, 9 wrong (all corrected), 4
unverifiable** (GitHub PR history; GitHub API unavailable 2026-12-16). Each correction was re-checked
against the pinned source before it was applied.

Corrections:
1. `arch_layer_by_layer.md` §2.5: hc weight bytes per block are 2 × 1,966,080 B = 3,932,160 B
   (`tensors.json:layers.0.hc_attn_fn` F32 [24, 20480]), not 2 × 393,216 B.
2. `dspark_mtp.md` §6: the shared LM-head read (1.32 GB bf16) is the largest byte item per draft
   step, ahead of the expert reads (≤ 952 MB).
3. `text_only_and_removal.md` §3 rewritten (major): the tech report and the Flash card call the
   architecture a **Causal Encoder-Decoder (CED)**. Layers 0–19 are the causal encoder, 20–39 the
   decoder; layer 20 is the decoder's only long-range KV source and projects the residual stream
   after layer 19. It is not a seq2seq encoder-decoder (no cross-attention, all attention causal).
   Downstream statements re-checked and updated in `arch_layer_by_layer.md` (§0, §3.4 mapping to
   CED/CSA2 modes, §8 layer-removal consequences), `kv_cache_and_attention.md` §2,
   `flash_vs_1214.md` §5, `papers_and_reports.md` §3 and `open_questions.md` (A.7, A.20, C).
4. `open_questions.md` A.9: 890 B/token is stated by the tech report (p.1 L17-L19, p.14 L678-L706),
   not an inference.
5. `open_questions.md` B.1: same; cite the report for 890 B/token.
6. `open_questions.md` A.18: noise token 128799 is `<｜System｜>`, 129264 is `<｜deepseek_image｜>`
   (`tokenizer.json` @1589eba).
7. `prompt_encoding_and_tools.md` §4: the Flash Jinja template defaults to "high" (75) and accepts
   integer efforts 1–100 (`[HFLASH]/chat_template.jinja#L18-L23`).
8. `flash_vs_1214.md`: the releases share the reference *model* code; `inference/generate.py` and
   `image_processor.py` changed in 1214.
9. `runtime_source_map.md` A: vLLM `scoring_func` defaults to sqrtsoftplus; MegaMoE accepts only
   sqrtsoftplus (not "sqrtsoftplus only for MegaMoE").

Inference labels and stale unknowns updated from the tech report and pinned sources:
- (Q) packed KV format is the report's production format (`kv_cache_and_attention.md`); index-scan
  dominance labelled INFERRED; deeper indexers restricted to the candidate pool in production
  (Hierarchical Sparse Indexer), 5× / ≈ 2.5× scope stated.
- Hyper-connection `pre` lag explained by Single-Pass mHC (`arch_layer_by_layer.md` §2.5, A.3).
- DSpark acceptance: confidence-scheduled verification per the report and DSpark abstract; exact
  verifier still not in released code (`dspark_mtp.md` §5, A.1).
- ViT shape readings confirmed in `inference/vision.py` (oid 77af0bde) (`text_only_and_removal.md` §1).
- DSpark shards 44–46 differ pairwise across releases (`flash_vs_1214.md` §6, INFERRED weight change).
- vLLM recipe's 183.1 GiB Engram excludes 5.72 GiB of scales (`vllm.md`).
- Tokenizer: 3 of the 1,283 added tokens re-declare base ids 0–2.
- unsloth 1214 GGUF tree: added UD-Q8_K_XL (473.5 GiB), `dspark/` (7.9 GiB) and `engram/` folders.

Publication cleanups:
- Removed scratch paths, "local copy" / "my script" wording and agent references.
- Tech-report citations converted to `tech report p.N Lx-Ly` (PDF sha256 `ba68e2e4…eac08d`,
  `pdftotext -layout`, poppler 24.02.0; defined in `papers_and_reports.md`).
- GitHub PR claims for llama.cpp, mlx-lm and transformers marked "unverified (GitHub API unavailable
  2026-12-16)" (`sglang_llamacpp_mlx.md`).
- Project-specific notes moved out of the public files.
- `docs/architecture/deepseek_v41_flash_1214.md` updated with the CED split and the tightenings in
  `open_questions.md` §B.

## 1.0.0 (2026-12-16)
- Initial KB for `deepseek-ai/DeepSeek-V4.1-Flash-1214` @ `1589ebaad349c28fa53ee02584ff0b48c1728522`.
- 15 reference files extracted from the pinned `config.json`, `inference/` code, safetensors
  headers, the model card, and vLLM / SGLang / llama.cpp / mlx-lm / transformers at pinned
  commits.
- An independent citation-verification pass was run before publication. Its corrections are listed
  under 1.1.0.
