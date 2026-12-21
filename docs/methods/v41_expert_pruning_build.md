# Building an expert-pruned DeepSeek-V4.1-Flash-1214 checkpoint

Method and commands only. This file contains no expert-subset data and no results. Keep files are
inputs and are never committed.

- Code: `src/edgecoder/flagship/prune_checkpoint.py` (library), `scripts/prune_v41.py` (CLI),
  `tests/test_prune_checkpoint.py` (offline tests on a synthetic checkpoint).
- Source: `deepseek-ai/DeepSeek-V4.1-Flash-1214` @ `1589ebaad349c28fa53ee02584ff0b48c1728522` (MIT).
  The builder reads it with HTTP byte-range requests, or from a local copy with `--source-dir`.
- Citations below point to the pinned checkpoint files, in the form used by `docs/kb/deepseek-v41/`.

## 1. What the builder changes and what it leaves alone

For each MoE layer named in the keep file, the builder does three things.

1. **Drops removed experts.** All six tensors of each removed expert go:
   `ffn.experts.<e>.w{1,2,3}.weight` (packed MXFP4, I8) and `ffn.experts.<e>.w{1,2,3}.scale`
   (E8M0, one per 32 along K). These are the only per-expert tensors in the checkpoint: a script
   over the 48 shard headers finds 6 per expert, in all 40 layers and in the 3 `mtp.*` stages.
2. **Renumbers the kept experts as 0..n−1, in ascending original id.**
3. **Slices the expert-indexed router tensors with the same index list.** These are
   `ffn.gate.weight` (BF16 [E, 5120]), `ffn.gate.bias` (F32 [E], the selection-only bias) and
   `ffn.gate.bias_vl` (F32 [E], the image-token bias). Outside the experts, no other tensor has an
   expert dimension (header scan).

Everything else is copied byte for byte, so dtypes, shapes, E8M0 scales and 32×32 block layouts
are preserved. That covers:
- shared experts
- attention, compressor and indexer
- Engram tables and projections
- hyper-connection parameters and norms
- embedding and head
- DSpark (`mtp.*`)
- vision

Each output shard keeps the source shard's name. Tensors stay in source byte order. The header
records the builder version and the expert-subset fingerprint.

## 2. Routing semantics the pruned model must reproduce

Reference: `inference/model.py`, summarised in `docs/kb/deepseek-v41/routing_math.md`.

- **Scores.** `sqrt(softplus(W_g x))` in fp32 (`inference/model.py:L813-L819`).
- **Selection.** `topk(score + bias, k)`. The bias steers selection only (`L823-L824`). Removing
  experts is therefore the same as setting their biased score to −inf before top-k
  (`routing_math.md` §6.3).
- **Weights.** Taken from the unbiased scores of the selected experts, renormalised over the
  selected k, then multiplied by `route_scale` = 1.5 (`L825-L828`). The pruned model does exactly
  this over its kept experts, so the routed weights still sum to 1.5.
- **Groups and hash routing.** There is no group-limited routing (no `n_group`/`topk_group`) and no
  hash or token-id routed layer. All 40 backbone layers and all 3 DSpark stages use the learned
  `Gate` (`routing_math.md` §1, §4).
  - The builder refuses checkpoints where either assumption fails: `tid2eid`-style tensors, hash
    config keys, `n_group` > 1, or a pruned layer without `gate.weight`/`gate.bias`.
- **Why the order is preserved.** `MoE.forward` adds expert outputs into an fp32 buffer in
  ascending expert id (`L896-L902`). Fp32 addition is not associative, so a different order would
  break bit-identity with the masked model.
- **Expert-parallel split.** E must be divisible by world_size (`L865`; `inference/convert.py:L97`).
  `--tp-multiple` enforces this on the kept counts.
- **Image tokens.** `bias_vl` is sliced together with `bias`. `--drop-vision` removes it, together
  with the vision tower.
- **DSpark.** The `mtp.*` stages have their own 128-expert id space and their own gates
  (`L142-L149`). Backbone expert subsets do not apply to them, so they are copied unchanged by default.
  A keep file may list `"mtp": {"0": [...], ...}` to prune them consistently, using the same rules
  as the backbone.

### Optional full-router sidecar (`--keep-full-router`)

The option writes `router_full.safetensors` next to the model shards. For each pruned layer it
holds:
- `<layer>.ffn.gate.full_weight`, `full_bias`, `full_bias_vl`: the unpruned gate rows and biases,
  byte copies of the source
- `<layer>.ffn.gate.kept_ids` (I32 [n]): the original id of each kept expert, so that
  `kept_ids[new] = old`

This file is metadata for runtime components such as an expert cache that needs to see which
removed experts the context asks for. It is listed in `prune_manifest.json` (`"sidecar": true`),
but not in `model.safetensors.index.json`, so loaders never treat it as model weights. With or
without the option, the model shards and the index are byte-identical (tested). The file is about
0.15 GiB for 40 layers: one BF16 [384, 5120] gate plus two F32 [384] biases per layer.

## 3. Non-uniform retention (a different count per layer)

The reference `ModelArgs` has one `n_routed_experts` for all backbone layers. `get_moe_config`
returns it for every layer below `n_layers` (`inference/model.py:L63`, `L142-L149`), and `Gate`
and `MoE` size themselves from it (`L800-L809`, `L862-L885`). The builder offers two output
forms.

| `--nonuniform` | checkpoint | config | runtime requirement |
|---|---|---|---|
| `count` (default) | each layer stores exactly its kept experts; gate rows = layer count | `n_routed_experts` = max count, plus `n_routed_experts_per_layer` (list of 40) | read the per-layer list. The reference needs `get_moe_config` to return `per_layer[layer_id]` for backbone layers (3 lines) |
| `pad` | smaller layers are padded to the max with zero experts (E8M0 scale 2^0) whose gate rows are 0 and whose bias is −inf | uniform `n_routed_experts` | none. A padded expert is never selected because every layer keeps at least k real experts. Costs 18,800,640 B per padded slot |

When all layers keep the same count, both modes give the same output and set `n_routed_experts`
to that count.

What each engine would need for `count` mode. All of this is **INFERRED** from the routing entry
points listed in `docs/kb/deepseek-v41/runtime_source_map.md`; none of it has been verified by
running the engine.
- **vLLM.** `DeepseekV4MoE.__init__` (`vllm/models/deepseek_v4/nvidia/model.py` L211-L347 at
  `b66b8efa`) builds its gate and `FusedMoE` from the config's expert count. It would need the
  count per layer index.
- **SGLang.** `DeepseekV2MoE` / `MoEGate` (`python/sglang/srt/models/deepseek_v2.py` L608-L965 at
  `c1afbba7`) would need the same.
- **llama.cpp.** `llama-hparams.cpp` L82-L95 already has a per-layer `n_expert_used` array, but
  `deepseek41.cpp` calls it with the default layer. Whether the expert count itself can vary per
  layer is unknown (not read). A GGUF converter would also need per-layer tensor shapes.
- **mlx-lm.** `Router` / `Experts` (`mlx_lm/models/deepseek_v41/layers.py` L476-L560 at `7c8a2a6f`)
  would need the per-layer count. Upstream mlx-lm refuses checkpoints with Engram layers anyway
  (`sglang_llamacpp_mlx.md` §3).

`pad` mode runs on all four engines without changes, at the cost of the padded bytes.

## 4. Determinism, resumability, fingerprints

- **Expert-subset fingerprint.** The sha256 of the canonical JSON
  `{"format":"edgecoder-keepset-v1","keep":{"layers.0":[sorted ids],...}}`, with sorted keys and
  no whitespace. It does not depend on the order of the input file.
- **Determinism.** The plan is a pure function of the source headers, the keep file and the
  options. The output header and bytes contain no timestamps, so a rerun gives bit-identical
  shards. The tests check this.
- **Atomic writes.** Each shard is streamed to `<name>.partial`, fsynced, and then renamed. Only
  after that is `.done/<name>.json` written atomically, containing the file size, file sha256,
  header sha256 and per-tensor sha256.
- **Resuming.** A rerun skips a shard when its marker, its file size and its header hash all
  match the plan. With `--verify-existing` it also re-hashes the file. A different keep file
  changes the header, so stale shards are rebuilt.
- **Manifest.** `prune_manifest.json` records the following:
  - builder version and git state
  - the exact command
  - source repo and revision
  - expert-subset fingerprint and per-layer counts
  - options and config changes
  - per-shard file sha256
  - per-tensor source name, output name, kind, dtype, shape, bytes and sha256
  - byte totals by component, and dropped bytes
- **Other outputs.** The build also writes `model.safetensors.index.json`, the updated
  `config.json` and `inference/config.json`, and `keepset.json` (the canonical keep list).
- **Memory.** Bounded by the read chunk (default 64 MiB) times the parallel reads. Gate tensors
  (3.9 MB) are read whole.

## 5. Commands

```bash
# 0. environment
uv venv && uv pip install -e ".[ml,dev]"
pytest -q tests/test_prune_checkpoint.py

# 1. keep file: from per-layer rankings (most important first) at a retention level,
#    uniform or per layer; counts are rounded to --tp-multiple
python scripts/prune_v41.py derive --ranking ranking.json --retention 0.75 --out keep.json
python scripts/prune_v41.py derive --ranking ranking.json --retention-per-layer ret.json --out keep.json
python scripts/prune_v41.py fingerprint --keep keep.json

# 2. header-only plan: exact output bytes by component, config changes (reads ~10 MB of headers)
python scripts/prune_v41.py plan --keep keep.json [--drop-vision] [--drop-dspark] [--nonuniform pad]

# 3. build (resumable; rerun the same command after an interruption)
python scripts/prune_v41.py build --keep keep.json --out /path/to/pruned --min-free-gb 5
python scripts/prune_v41.py build --keep keep.json --out /path/to/pruned --verify-existing

# 4. copy the tokenizer and inference code next to the shards, unchanged
#    (tokenizer.json, tokenizer_config.json, inference/*.py, encoding/)
```

Keep files can be JSON (`{"layers": {"0": [ids...], ...}, "mtp": {...}}`) or a torch file holding a
`[40, 384]` bool mask, or a dict of masks selected with `--keep-name`.

## 6. How equivalence is verified

Bit-identity of the pruned model with the masked full model is the acceptance test.

1. **Offline.** `tests/test_prune_checkpoint.py` on a synthetic checkpoint checks:
   - renumbering, row slicing and byte copies
   - config, index and manifest
   - determinism and resume
   - refusals
   - masked vs pruned routing and MoE output, bit-identical with a single-threaded gate
2. **Real weights, streamed.** A layer-streamed CPU executor runs the unmodified reference
   `model.py`, with CPU stand-ins for its kernels, on a real prompt prefix, carrying two arms
   through all 40 layers:
   - **masked:** the native tensors plus an expert mask (biased score set to −inf)
   - **pruned:** every tensor rendered through the build plan, with the Block built from the
     emitted config
   After every layer it checks:
   - the hidden state and the hyper-connection pre-mix are bit-identical in the two arms
   - the pruned picks map one-to-one onto the masked picks (`keep[idx_pruned] == idx_masked`, slot
     by slot), with identical weights
   - every pruned tensor's raw bytes match its source
3. **Controls that make bit-identity a well-posed target.** Two things can make the arms differ
   without any error in the build:
   - **Gate GEMM shape.** The masked arm multiplies by the full [384, 5120] gate, the pruned arm by
     [n, 5120]. A BLAS kernel is free to reduce differently for different N. The harness can
     compute the gate as one dot product per expert row (`--gate-gemm rowdot`), which is
     independent of N, and it records the BLAS full-vs-sliced logit comparison as a diagnostic.
   - **Tie order.** `torch.topk` does not specify the order of tied values. The harness can break
     exact ties in score + bias by lowest expert index in both arms (`--tiebreak stable`). Because
     renumbering preserves the order, that rule picks corresponding experts in both arms. It also
     records how often reference `topk` disagrees with the stable rule.

   A runtime that wants pruned ≡ masked bit for bit needs both properties: an N-independent gate
   reduction and a deterministic lowest-index tie-break.
