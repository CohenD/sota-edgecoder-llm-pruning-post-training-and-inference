# DeepSeek-V4.1-Flash(-1214) knowledge base

Version: see `KB_VERSION`. History: `CHANGELOG.md`.

Pinned checkpoint: HF `deepseek-ai/DeepSeek-V4.1-Flash-1214` @
`1589ebaad349c28fa53ee02584ff0b48c1728522` (MIT). Every fact carries a citation at that revision or at
a pinned runtime commit. **INFERRED** marks reasoning or arithmetic that no source states directly.
"Unknown" means the sources are silent.

## Citation forms

| Form | Meaning |
|---|---|
| `inference/<file>.py:Lx-Ly` | line range in the pinned HF file |
| `config.json:<key>` | HF config; text keys sit under `text_config` |
| `tensors.json:<name>` | dtype/shape of a tensor in the safetensors headers of the 48 pinned shards |
| `[H1214]`, `[HFLASH]`, `[H1017]`, `[HV4]` | HF repos at the revisions in `flash_vs_1214.md` |
| `[V]`, `[R]`, `[SGL]`, `[LCPP]`, `[MLX]`, `[TF]`, `[DSR]` | runtime repos at the SHAs in `runtime_source_map.md`, `vllm.md` and `sglang_llamacpp_mlx.md` |
| `<org>/<repo>@<sha>:<path>:Lx-Ly` | file in a GitHub repo at a pinned commit |
| `tech report p.N Lx-Ly` | V4.1 tech report PDF (sha256 `ba68e2e4…eac08d`), page N, lines of its `pdftotext -layout` text; defined in `papers_and_reports.md` |

## Files

| Question | File |
|---|---|
| Forward pass, shapes per layer, CED encoder/decoder split | `arch_layer_by_layer.md` |
| Gate math; changing k or removing experts | `routing_math.md` |
| What is cached per token; KV bytes at 128K / 500K / 1M | `kv_cache_and_attention.md` |
| Engram hashing, sizes, prefetch/offload | `engram.md` |
| DSpark draft/verify | `dspark_mtp.md` |
| Dtypes, scale formats, kernels, `convert.py`, byte inventory | `numerics_and_checkpoint.md` |
| Dropping vision; what must not be dropped; "causal encoder-decoder" | `text_only_and_removal.md` |
| Chat template, thinking modes, reasoning effort, tool calls | `prompt_encoding_and_tools.md` |
| Flash vs -1017 vs -1214 | `flash_vs_1214.md` |
| vLLM recipe and implementation | `vllm.md` |
| SGLang / llama.cpp / MLX / transformers support | `sglang_llamacpp_mlx.md` |
| Where to patch routing, quantization, KV or spec decoding in each engine | `runtime_source_map.md` |
| Every class and function in the reference code | `source_map.md` |
| Papers and reports, tech-report section map | `papers_and_reports.md` |
| Unresolved questions and known discrepancies | `open_questions.md` |

Experimental findings about V4.1 (measurements, ablations) are not published here; they live in the
gitignored `private/kb/deepseek-v41/`.
