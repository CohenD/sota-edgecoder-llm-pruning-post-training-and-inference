# Source map: every class and function in the reference inference code

Revision: `1589ebaad349c28fa53ee02584ff0b48c1728522`.
- Line ranges come from `ast.parse` of the files at the pinned revision. The files were parsed, never executed.
  Ranges include decorators.
- Nested `@T.prim_func` bodies in `kernel.py` are listed under their factory.
- Files size (lines):
  - `model.py` 1312
  - `kernel.py` 591
  - `engram.py` 184
  - `convert.py` 205
  - `generate.py` 220

Imported modules not mapped here (present at the pinned revision):
- `image_processor` (`inference/model.py:L11`, `inference/generate.py:L26`)
- `vision` (`inference/model.py:L21`)
- `encoding` (`inference/generate.py:L17-L25`)

## inference/model.py

| symbol | lines | purpose |
|---|---|---|
| module globals `world_size`, `rank`, `default_dtype`, `fp8_block_size`, `fp4_block_size`, `scale_fmt`, `scale_dtype` | L23-L30 | Process-wide TP rank and size; default Linear dtype fp8; 32-element quant blocks; ue8m0 / E8M0 scales |
| `set_dtype` | L33-L41 | Context manager that temporarily overrides torch's default dtype (used for fp32 hc params) |
| `ModelArgs` | L44-L149 | Dataclass of runtime + architecture fields; names equal `inference/config.json` keys; defaults are a small self-test model |
| `ModelArgs.vision_enabled` | L138-L140 | True iff `vision_n_layers > 0` |
| `ModelArgs.get_moe_config` | L142-L149 | (routed, activated) experts per layer: backbone (384, 6), DSpark layers (128, 3) |
| `ParallelEmbedding` | L152-L178 | Vocab-sharded embedding with mask + all-reduce |
| `ParallelEmbedding.__init__` | L156-L166 | Allocate this rank's [vocab/ws, dim] rows |
| `ParallelEmbedding.forward` | L168-L178 | Look up ids, zero off-rank rows, all-reduce |
| `linear` | L181-L207 | Dispatch by weight dtype: FP4 → act_quant + `fp4_gemm`; FP8 → act_quant + `fp8_gemm`; else `F.linear` |
| `Linear` | L210-L243 | Linear layer with bf16 / fp8 (32×32 E8M0 scale) / fp4 (1×32 E8M0 scale) weights |
| `Linear.__init__` | L214-L240 | Allocate weight and `scale` per dtype; attach scale to `weight.scale` |
| `Linear.forward` | L242-L243 | Call `linear()` |
| `ColumnParallelLinear` | L246-L257 | Output-dim-sharded Linear |
| `ColumnParallelLinear.__init__` | L249-L254 | Divide out_features by world_size |
| `ColumnParallelLinear.forward` | L256-L257 | Local GEMM, no communication |
| `RowParallelLinear` | L260-L278 | Input-dim-sharded Linear with fp32 all-reduce |
| `RowParallelLinear.__init__` | L264-L269 | Divide in_features by world_size |
| `RowParallelLinear.forward` | L271-L278 | Partial GEMM, fp32 all-reduce, optional bias |
| `RMSNorm` | L281-L293 | RMSNorm computed in fp32 |
| `RMSNorm.__init__` | L282-L286 | Weight initialised to ones; eps |
| `RMSNorm.forward` | L288-L293 | x · rsqrt(mean(x²) + eps) · w, cast back |
| `ParallelEngramEmbedding` | L296-L325 | Row-sharded FP8 n-gram table with per-row E8M0 scales, dequantised on lookup |
| `ParallelEngramEmbedding.__init__` | L299-L310 | Allocate ⌈rows/ws⌉ × 256 FP8 + ×8 E8M0 |
| `ParallelEngramEmbedding.forward` | L312-L325 | Masked lookup, dequant to bf16, all-reduce |
| `Engram` | L328-L365 | Gated write of hashed n-gram memory into all hc copies |
| `Engram.__init__` | L335-L348 | Table, `wkv` (6144 → 5·5120), `q_weight`, `k_weight` |
| `Engram.forward` | L350-L365 | Key per copy + shared value; normalised dot → signed-sqrt sigmoid gate; residual add |
| `precompute_freqs_cis` | L368-L389 | RoPE complex frequencies, with YaRN when original_seq_len > 0 (lru_cache 2) |
| `apply_rotary_emb` | L392-L406 | In-place interleaved-pair rotation; `inverse` conjugates |
| `get_window_topk_idxs` | L409-L426 | Sliding-window slot indices for prefill (causal band) or decode (whole ring); −1 = empty |
| `Compressor` | L429-L485 | Softmax-gated pooling of r tokens into one 512-d latent (r = 1: plain projection) |
| `Compressor.__init__` | L437-L456 | `wkv`, `wgate` (fp32 if r > 1), RMSNorm, partial-group state buffers |
| `Compressor.forward` | L458-L485 | Prefill: pool full groups, stash the remainder. Decode: fill a slot, pool when the group completes; else None |
| `Indexer` | L488-L581 | Per-query top-k selection over compressed positions (FP4 side attention) |
| `Indexer.__init__` | L496-L525 | `wq_b`, `weights_proj`; `wk` / `k_norm` / `k_cache` only for KV sources; candidate flags |
| `Indexer.forward` | L527-L581 | Append index keys; score = Σ_h w_h ReLU(q_h·k); causal + candidate masks; top-k → indices |
| `select_candidate_blocks` | L584-L611 | Level-1 filter: best-position block scores, pin newest block, keep top-N blocks as a mask |
| `Attention` | L614-L791 | Low-rank-Q, single-latent (K = V) attention over window + compressed sparse sets, grouped low-rank output |
| `Attention.__init__` | L623-L699 | Projections, sink, window / compressed caches, source roles, per-layer RoPE table |
| `Attention._window_kv` | L701-L721 | Project + RoPE + FP8 qdq window KV; prefill seeding or decode ring write; indices |
| `Attention._compress_topk_idxs` | L723-L738 | Run this layer's indexer (index source) or reuse the published top-k |
| `Attention._compress_kv` | L740-L764 | Compress (KV source), index, then RoPE + FP4 qdq + cache write; return the shared compressed KV |
| `Attention.forward` | L766-L791 | q path, KV concat, `sparse_attn`, inverse RoPE, FP8 qdq, grouped `wo_a` einsum, `wo_b` |
| `Gate` | L794-L829 | MoE router: sqrtsoftplus scores; bias (or `bias_vl`) for selection only; renormalise; ×route_scale |
| `Gate.__init__` | L798-L809 | `weight` [E, dim], `bias` fp32 [E], optional `bias_vl` |
| `Gate.forward` | L811-L829 | Returns (weights fp32 [n, k], indices [n, k]) |
| `Expert` | L832-L853 | SwiGLU FFN with swiglu_limit clamps; routing weight applied before `w2` |
| `Expert.__init__` | L836-L841 | `w1`, `w2`, `w3` Linears (FP4 for routed, FP8 for shared) |
| `Expert.forward` | L843-L853 | silu(clamp(w1 x)) · clamp(w3 x) · weight → `w2` |
| `MoE` | L856-L906 | Routed experts (rank-local subset) + one shared expert |
| `MoE.__init__` | L860-L889 | Expert range per rank, `Gate`, experts list (None off-rank), shared expert |
| `MoE.forward` | L891-L906 | Gate, per-expert gather/scatter accumulate (fp32), all-reduce, add shared |
| `Block` | L909-L996 | One transformer layer on a 4-copy hyper-connection stream (attention + MoE, optional Engram) |
| `Block.__init__` | L921-L948 | attn, ffn, engram, norms, hc_{attn,ffn}_{fn,base,scale} (fp32) |
| `Block.hc_mixes` | L950-L957 | RMS-scaled projection of the flattened stream → `hc_split_sinkhorn` → (pre, post, comb) |
| `Block.hc_pre` | L959-L962 | Weighted sum of the copies → sublayer input |
| `Block.hc_post` | L964-L968 | post ⊗ output + combᵀ · residual → new copies |
| `Block.forward` | L970-L996 | attention then MoE with the one-sublayer pre-mix lag; returns (stream, next pre_mix) |
| `ParallelHead` | L999-L1019 | Vocab-sharded LM head held in fp32; last position by default; all-gather |
| `ParallelHead.__init__` | L1000-L1008 | Allocate fp32 [vocab/ws, dim] |
| `ParallelHead.forward` | L1010-L1019 | Logits fp32, gathered across ranks |
| `get_dspark_topk_idxs` | L1022-L1031 | DSpark indices: all filled ring slots + all block slots for every draft query (bidirectional block) |
| `DSparkAttention` | L1034-L1077 | Window attention of 5 draft positions over projected main-model KV + the block itself |
| `DSparkAttention.forward` | L1035-L1077 | Prefill: seed the ring from `main_x`. Decode: write main KV, attend, output projections |
| `DSparkMarkovHead` | L1080-L1089 | Rank-256 bigram logit bias (embed → head) |
| `DSparkMarkovHead.__init__` | L1081-L1084 | `ParallelEmbedding(V, 256)` + `ParallelHead(V, 256)` |
| `DSparkMarkovHead.forward` | L1086-L1089 | Return (bias logits [B, V], embedding [B, 256]) |
| `DSparkConfidenceHead` | L1092-L1100 | Scalar per draft position from [hidden; markov_embed] |
| `DSparkConfidenceHead.__init__` | L1093-L1096 | `proj` Linear(5376 → 1) in fp32 |
| `DSparkConfidenceHead.forward` | L1098-L1100 | Concatenate, project, squeeze |
| `DSparkBlock` | L1103-L1159 | DSpark stage (`mtp.*`): `Block` with `DSparkAttention`; stage 0 owns `main_proj`; last stage owns heads |
| `DSparkBlock.__init__` | L1108-L1123 | Stage-specific modules (`main_proj` / `main_norm`; `norm` / `markov_head` / `confidence_head`) |
| `DSparkBlock.forward` | L1125-L1129 | Prefill: seed the KV ring only. Decode: `Block.forward` with `main_x`, no VL bias |
| `DSparkBlock.forward_embed` | L1131-L1138 | `main_x` = norm(main_proj(main_hidden)); draft ids = [token, noise×4] → embed → 4 copies |
| `DSparkBlock.forward_head` | L1140-L1159 | Collapse, shared head, sequential Markov-biased sampling of 5 drafts, confidence |
| `make_identity_pre_mix` | L1162-L1166 | One-hot (copy 0) initial pre-mix |
| `SharedAttentionRuntime` | L1169-L1179 | Slots for `compress_kv`, `index_k`, `topk_idxs` and `candidates` handed down the stack |
| `SharedAttentionRuntime.__init__` | L1175-L1179 | Initialise the slots to None |
| `shared_attn` (instance) | L1182-L1183 | The single process-wide runtime |
| `Transformer` | L1186-L1285 | Full model: embed, 40 blocks, norm, head, DSpark stages, optional vision |
| `Transformer.__init__` | L1190-L1225 | Set globals, Engram layout + hash state (needs tokenizer), modules, tie DSpark embed / head |
| `Transformer.encode_image` | L1227-L1229 | ViT → aligner features |
| `Transformer.merge_image_embeddings` | L1231-L1242 | Overwrite image spans of h with delimiters + image features |
| `Transformer.forward` | L1244-L1275 | Hash, embed, expand, Engram + blocks, capture DSpark taps, collapse, head, sample |
| `Transformer.forward_spec` | L1277-L1285 | Run the DSpark stages; returns None at prefill, else (draft ids, logits, confidence) |
| `sample` | L1288-L1295 | Gumbel-max sampling (argmax at temperature 0) |
| `__main__` self-test | L1298-L1312 | Small random model: prefill 128 + 22 decode steps, with `forward_spec` each step |

## inference/kernel.py

| symbol | lines | purpose |
|---|---|---|
| `pass_configs`, dtype names | L9-L19 | TileLang pass config (warp specialisation and TMA lowering off); dtype string constants |
| `fast_log2_ceil` | L22-L27 | ⌈log2 x⌉ from IEEE-754 bits |
| `fast_pow2` | L30-L33 | 2^n from IEEE-754 bits |
| `fast_round_scale` | L36-L37 | Power-of-two scale ≥ amax/max |
| `act_quant_kernel` | L40-L95 | TileLang factory: block-wise FP8 quant (or in-place quant-dequant) of [M, N] rows |
| `act_quant_kernel.act_quant_kernel_` | L54-L93 | prim_func body: amax, scale, clip, cast, store scales |
| `act_quant` | L98-L124 | Python wrapper; returns (fp8, scales) or overwrites x in place |
| `fp4_quant_kernel` | L127-L181 | TileLang factory: block-wise FP4 quant with E8M0 (power-of-two) or E4M3 scales |
| `fp4_quant_kernel.fp4_quant_kernel_` | L138-L179 | prim_func body |
| `fp4_act_quant` | L184-L204 | Wrapper for the FP4 quantiser (indexer: 32/E8M0; compressed KV: 16/E4M3) |
| `fp8_gemm_kernel` | L207-L274 | TileLang factory: FP8 × FP8 GEMM with per-block scales, two-level fp32 accumulation |
| `fp8_gemm_kernel.fp8_gemm_kernel_` | L226-L272 | prim_func body |
| `fp8_gemm` | L277-L307 | Wrapper: shape checks, allocate the output in the default dtype |
| `sparse_attn_kernel` | L310-L389 | TileLang factory: index-gather attention, online softmax, attention sink |
| `sparse_attn_kernel.sparse_attn_kernel_` | L327-L387 | prim_func body |
| `sparse_attn` | L392-L403 | Wrapper: pad heads to 16, launch, strip padding |
| `hc_split_sinkhorn_kernel` | L406-L462 | TileLang factory: pre / post / comb from mixes, Sinkhorn normalisation of comb |
| `hc_split_sinkhorn_kernel.hc_split_sinkhorn_kernel_` | L412-L460 | prim_func body |
| `hc_split_sinkhorn` | L465-L474 | Wrapper: allocate pre / post / comb and launch |
| `fp4_gemm_kernel` | L477-L559 | TileLang factory: FP8 activation × FP4 weight GEMM (FP4 → FP8 in shared memory) |
| `fp4_gemm_kernel.fp4_gemm_kernel_` | L509-L557 | prim_func body |
| `fp4_gemm` | L562-L591 | Wrapper: shape checks, allocate the output in the default dtype |

## inference/engram.py

| symbol | lines | purpose |
|---|---|---|
| `find_next_prime` | L9-L14 | Smallest unused prime above `start` (sympy `isprime`) |
| `build_compressed_token_map` | L17-L61 | Tokenizer id → normalised-string class id (99,092 classes) |
| `compute_hash_multipliers` | L64-L83 | Per-layer odd int64 multipliers from `default_rng(10007·layer)` |
| `EngramLayout` | L86-L126 | Frozen dataclass: layer ids, rows, primes per (layer, n-gram, head), heads, head_dim |
| `EngramLayout.from_args` | L102-L126 | Draw disjoint primes in order from `engram_vocab_size − 1`; None if no Engram layers |
| `NgramHashState` | L129-L184 | Module holding the token map, primes, offsets, multipliers and history cache |
| `NgramHashState.__init__` | L140-L157 | Build the token map (assert the vocab size), offsets, multipliers, buffers |
| `NgramHashState.forward` | L159-L184 | Rolling XOR hash of 2..4-grams per head → row ids [B, L, layers, 24] |

## inference/convert.py

| symbol | lines | purpose |
|---|---|---|
| `FP4_TABLE` | L13-L15 | E2M1 code → value table |
| `cast_e2m1fn_to_e4m3fn` | L18-L53 | FP4 (1×32 E8M0) → FP8 E4M3 with 32×32 E8M0 block scale |
| `mapping` | L56-L64 | Sharding dimension per key (embed, wq_b, wo_a, wo_b, head, attn_sink, weights_proj) |
| `infer_num_experts` | L67-L77 | Max expert index + 1 for the backbone and `mtp.` from tensor names |
| `main` | L80-L189 | Rename, shard per rank (experts by range, Engram rows padded, mapped dims narrowed), dequantise `wo_a`, convert expert dtype, save, copy the tokenizer |
| `__main__` CLI | L192-L205 | `--hf-ckpt-path --save-path --model-parallel --expert-dtype {fp8, fp4} --tokenizer-path` |

## inference/generate.py

| symbol | lines | purpose |
|---|---|---|
| `generate` | L29-L89 | Batch AR generation: prefill to the shortest prompt length, then 1-token decode steps, forcing prompt tokens, EOS handling. No speculation |
| `prepare_case` | L92-L98 | Encode a message case (`encoding`) and build VL inputs (`image_processor`) |
| `main` | L101-L198 | Distributed setup, build the model (bf16 default dtype), load the per-rank shard, interactive or file-driven generation |
| `__main__` CLI | L201-L220 | `--ckpt-path --config --input-file --interactive --max-new-tokens --temperature --thinking-mode` |
