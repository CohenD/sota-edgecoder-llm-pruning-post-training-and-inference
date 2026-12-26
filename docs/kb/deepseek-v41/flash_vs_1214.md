# DeepSeek-V4.1-Flash vs -1017 vs -1214: what changed

Bottom line (verified):
- The three releases share the architecture, config.json, tokenizer and reference model code
  (inference/model.py, kernel.py, engram.py, convert.py and vision.py are byte-identical;
  inference/generate.py and image_processor.py changed in 1214).
- 1214 has new weights: all 48 shards differ. Every tensor name, dtype and shape is the same.
- The encoder renders the same prompt text. Only its tokenization changed: special-token
  spellings in user and tool text are now encoded as plain text.

## Source abbreviations

| Tag | Repo | Revision (HF commit sha) |
|---|---|---|
| HFLASH | https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash | 314113f8a7dadb388215396ba5fbee2c610a04d6 |
| H1017 | https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017 | 08c8657f02291e11b6f6b63e0e16014f8e748518 |
| H1214 | https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214 | 1589ebaad349c28fa53ee02584ff0b48c1728522 |
| HV4 | https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash | 60d8d70770c6776ff598c94bb586a859a38244f1 |

The data come from:
- the HF API `api/models/<repo>` and `api/models/<repo>/tree/<rev>?recursive=1`, which give file
  oids and LFS sha256
- `api/models/<repo>/commits/main`
- the safetensors headers of every shard, fetched with HTTP Range requests (first 8 bytes plus the
  header JSON only; no weights downloaded)

Raw API responses were archived at fetch time (not published).

## 1. Dates and revisions

| Repo | created | last modified | HF sha | files | license (card) | arXiv tag |
|---|---|---|---|---|---|---|
| DeepSeek-V4.1-Flash | 2026-09-10 | 2026-10-16 | 314113f8 | 90 | MIT | none |
| DeepSeek-V4.1-Flash-1017 | 2026-10-17 | 2026-11-10 | 08c8657f | 84 | MIT | none |
| DeepSeek-V4.1-Flash-1214 | 2026-12-12 | 2026-12-14 | 1589ebaa | 85 | MIT | none |
| DeepSeek-V4-Flash (predecessor) | 2026-04-22 | 2026-06-22 | 60d8d707 | n/a | MIT | arxiv:2606.19348 |

Commit histories (HF commits API):
- Flash, 17 commits. Notable ones:
  - dba1be0a "fix(encoding): preserve tool namespaces..." (2026-09-10)
  - 2cba9e42 "Adding chat template (#68)" (2026-10-01)
  - 8b3cec70 "Restore each indexer's K cache on incomplete compression steps (#12)" (2026-10-12)
  - 314113f8 "fix(encoding): preserve tool image order and current-turn thinking" (2026-10-16)
- 1017, 5 commits:
  - 1bae0e10 "Release DeepSeek-V4.1-Flash-1017" (2026-10-17 05:46)
  - 08c8657f "Add chat template (#11)" (2026-11-10)
- 1214, 4 commits:
  - 1745a579 initial commit (2026-12-12 15:40)
  - 075b4f04 upload (2026-12-14 06:05)
  - 8108c1f4 "Release DeepSeek-V4.1-Flash-1214" (2026-12-14 11:39)
  - 1589ebaa "Update README.md (#17)" (2026-12-14 15:00)
- The vLLM recipe dates the launch checkpoint 2026-09-09
  (https://github.com/vllm-project/vllm/blob/b66b8efad5f0020a9df0249ab1fff420c6dfc2a9/recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml#L210-L218).
  The HF repo creation time is 2026-09-10T02:17Z.
- `deepseek-ai/DeepSeek-V4.1-Flash-Base` and `deepseek-ai/DeepSeek-V4.1-Pro` return an auth error
  from the HF API. They are private or do not exist; not found.

## 2. File-listing diff (HF tree API, blob oid / LFS sha256)

| Category | Files |
|---|---|
| Identical blob in all three | LICENSE, **config.json** (oid 09917a91), **tokenizer.json** (oid 6a15814d), **tokenizer_config.json** (oid f3dad388), encoding/tests/test_input_1..5.json, encoding/tests/test_output_1..5.txt, inference/{README.md, config.json, convert.py, engram.py, kernel.py, **model.py** (oid 46cc8310), requirements.txt, run.sh, vision.py}, inference/examples/{example.txt, example_harmony.json, images/carrots.jpeg} |
| Differ Flash to 1017 (non-weight) | .gitattributes, README.md, chat_template.jinja |
| Differ 1017 to 1214 (non-weight) | .gitattributes, README.md, chat_template.jinja, encoding/README.md, encoding/encoding.py, encoding/test_encoding.py, inference/generate.py, inference/image_processor.py, inference/examples/images/corn.jpeg, model.safetensors.index.json |
| Only in Flash | .gitignore, DeepSeek_V41_Tech_Report.pdf, assets/dsv41_agentic_performance.png, assets/dsv41_kv_cache.png, evaluation/README.md, evaluation/dsh-minimal.patch |
| Only in 1214 | assets/dsv41_pareto.png |
| Weight shards | 48 in each repo. All 48 LFS sha256 differ in every pair (Flash/1017, 1017/1214, Flash/1214). Total shard bytes: 1214 = 510,296,712,944 (475.25 GiB); Flash = 510,296,708,312 |

The tech report PDF exists only in the Flash repo.
`intel-ai/DeepSeek-V4.1-Flash-MXFP4-Mixed-CT-AutoRound` @ f3f6db03bc931756c4f6e718480b6884231c13d5
also mirrors it.

## 3. Config and tensor diff

- config.json is byte-identical across Flash, 1017 and 1214 (git blob oid 09917a91 in all three HF
  trees).
  Selected values, cited at [H1214]/config.json:
  - `architectures ["DeepseekV41ForCausalLM"]`, `model_type deepseek_v41`
  - `quantization_config {quant_method fp8, weight_block_size [32,32], scale_fmt ue8m0, expert_dtype fp4}`
  - text: 40 layers, hidden 5120, 384 routed experts + 1 shared, top-6, `scoring_func sqrtsoftplus`,
    `topk_method noaux_tc`, `routed_scaling_factor 1.5`
  - `sliding_window 128`, `max_position_embeddings 1048576`, YaRN factor 16 from 65536
  - `engram_layer_ids [1,14]`
  - `num_nextn_predict_layers 3`, `dspark_block_size 5`, `dspark_n_routed_experts 128`,
    `dspark_num_experts_per_tok 3`
  - vision: 32 layers
  - Architecture semantics: see `arch_layer_by_layer.md`.
- model.safetensors.index.json:
  - same 96,085 tensor names
  - same `total_size` 510,286,023,000
  - only the shard assignment of 256 vision tensors moved, from shard 1 to shards 3-34
- Safetensors headers for all 48 shards of Flash and of 1214: **0 dtype or shape differences**.
  Dtype tensor counts (both): F8_E8M0 47,589; I8 47,232; BF16 520; F32 387; F8_E4M3 357.
  - I8 holds the packed FP4 experts, two E2M1 values per byte. INFERRED from `expert_dtype fp4`
    plus the I8 dtype.
  - F8_E8M0 holds the UE8M0 block scales.
- Conclusion: same architecture, new weights. Code that runs one release runs the others. The vLLM
  recipe states the same
  (https://github.com/vllm-project/vllm/blob/b66b8efad5f0020a9df0249ab1fff420c6dfc2a9/recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml#L124-L131
  and #L192-L204).

## 4. Encoder and template diff

- encoding.py, Flash/1017 to 1214:
  - adds `tokenize_prompt`, `_Prompt` span tracking and grounding-token handling
    ([H1214]/encoding/encoding.py#L56-L187, #L110-L127)
  - the golden output fixtures keep the same blob oids, so the rendered text is unchanged
- generate.py, 1017 to 1214:
  - `tokenizer.encode(encode_messages(...))` becomes `tokenize_prompt(encode_messages(...),
    tokenizer)` ([H1214]/inference/generate.py#L158)
  - EOS is appended to returned completions (#L87)
  - defaults unchanged: `--temperature 1.0`, `--thinking-mode chat`, `--max-new-tokens 200`
    (#L207-L209)
- chat_template.jinja:
  - effort map in Flash: `{"low":50,"medium":62,"high":75,"max":100}`
  - effort map in 1214: `{"none":75,"minimal":50,"low":50,"medium":75,"high":75,"xhigh":75,"max":100}`
    ([H1214]/chat_template.jinja#L27)
- Model card statement history:
  - the Flash card still says "This release does not include a Jinja-format chat template"
    ([HFLASH]/README.md#L160), though the repo gained one in commit 2cba9e42 (stale text)
  - the 1214 card calls the template "for reference only" ([H1214]/README.md#L67)

## 5. Model-card claims (verbatim facts, as claimed by the vendor)

Flash ([HFLASH]/README.md):
- L45: "multimodal Mixture-of-Experts (MoE) model with 552B backbone parameters", 1M context.
- L47: "Causal Encoder-Decoder (CED) ... 40-layer Transformer organized as a 20-layer causal encoder
  followed by a 20-layer decoder". It activates "8B parameters per token during prefill and 16B
  during decode". SWA Bounded Replay reduces persistent KV to about 1/8 of V4-Flash. How this maps
  onto the code (layers 0–19 encoder, 20–39 decoder, layer 20 the decoder's only KV source):
  `text_only_and_removal.md` §3.
- L49: CSA2 with Full/Reindex/Reuse modes, plus a Hierarchical Sparse Indexer. Global KV is
  "890 bytes per token", about 1/4 of DeepSeek-V4-Flash.
- L51:
  - Single-Pass mHC
  - Engram, 196B parameters
  - DSpark
  - 1 shared + 384 routed experts, 6 active
- L55: 45T tokens; sparse attention trained at 64K and extended to 1M at 34T tokens.
- L109-L111: evals at `reasoning_effort=100`, `temperature=1.0, top_p=0.95`.
- L172-L173: sampling `temperature 1.0`, `top_p 0.95 or 1.0`.

1017 ([H1017]/README.md#L45): "a minor update to DeepSeek-V4.1-Flash", with improvements in
reasoning, coding, agentic and visual benchmarks, and shorter outputs.

1214 ([H1214]/README.md):
- L41: an "upgraded release building on" Flash and 1017.
- L45-L51: benchmark table of vendor-reported numbers, 1214 vs 1017:

  | Benchmark | 1214 | 1017 |
  |---|---|---|
  | Terminal-Bench 4.1 | 61.1 | 39.2 |
  | Terminal-Bench Science 0.1 | 46.5 | 11.3 |
  | SWE-sweep | 13.1 | 4.9 |
  | OSWorld V2.1 (offline subset) | 83.3 | 74.9 |
  | THU-ResearchMath | 65.7 | 42.7 |

  The coding-agent rows were "evaluated using the Claude Code harness" (L55).
- L57: "keeps total output length comparable while using parallel tool calling to substantially
  reduce tool-call round trips".
- L79-L82: sampling `temperature 1.0`, `top_p 1.0`, 1M context, `max_tokens >= 256K`.
- L92: citation title "DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression" (2026).
  This matches arXiv 2609.19969; see papers_and_reports.md.

## 6. Is the architecture shared?

Yes, verified on four counts:
1. identical config.json
2. identical reference inference code (model.py, kernel.py, engram.py, vision.py, convert.py)
3. identical tensor names, dtypes and shapes in all 48 shard headers
4. identical tokenizer files

The DSpark drafter is shipped inside the target checkpoint (`mtp.{0,1,2}.*` per vLLM
`vllm/models/deepseek_v41/nvidia/dspark.py#L1-L12` @ b66b8efa). The DSpark tensors occupy dedicated
shards 44–46 in all three releases, and those shards' sha256 differ pairwise, so the stored drafter
bytes changed (INFERRED that the weights changed; tensor-level hashes not checked).

## 7. Implications for downstream use (INFERRED)

- Any header-level inventory, memory model or source-map entry written for Flash or 1017 applies
  unchanged to 1214.
- Quality and routing statistics (expert frequency, Engram usage, DSpark acceptance) do **not**
  transfer, because the weights differ. Profile 1214 directly.
- Community quantizations built from 1017 (most GGUF and NVFP4 builds) are not 1214 weights. Check
  `base_model` in each card.
