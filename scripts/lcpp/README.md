# llama.cpp path for expert-pruned DeepSeek-V4.1 (method; no results)

Pinned upstream: `ggml-org/llama.cpp` @ `96ffc6887ffc1661383339799b5ec9133230cc09` (MIT). The
files below were reviewed at that commit before anything was built or run. Build and run
third-party code through `scripts/sandbox_run.sh` (no network, `private/` hidden).

| file | what |
|---|---|
| `patches/0001-ggml-cpu-argsort-lowest-index-ties.patch` | CPU `GGML_OP_ARGSORT` (used by `ggml_argsort_top_k` for MoE routing) breaks exact ties by the lower index. Upstream uses `std::sort`, whose tie order depends on the row length, so a pruned router can pick a different member of a tie group than the masked full router. |
| `patches/0002-dsv41-per-layer-expert-count.patch` | `conversion/deepseek41.py` writes each layer's own expert count (`n_routed_experts_per_layer` from the builder's `count` mode; also `dspark_n_routed_experts_per_layer`); `src/models/deepseek41.cpp` takes the per-layer count from the router shape (as `nemotron-h` does) and passes it to `build_moe_ffn`. `expert_count` stays the maximum. Not needed for uniform keep sets or for `--nonuniform pad`. |
| `patches/0003-ggml-metal-argsort-lowest-index-ties-UNTESTED.patch` | the same tie rule for the Metal bitonic `kernel_argsort_f32_i32`. **Not compiled or run** (no Apple hardware here). The fused Metal `kernel_topk_moe_f32`, which the DSV4.1 router chain is meant to hit, already breaks ties by the lower index. |
| `dump_logits.cpp` | loads a GGUF (optionally extra shards via `DUMP_SHARDS`, e.g. a `--ple-only` Engram table), evaluates fixed token ids, greedy-decodes N tokens, and compares all logits bit for bit with a reference dump (`DUMP_REF`). |
| `v41_stream_gguf.py` | Hub byte ranges -> builder plan (drop/renumber/slice) -> llama.cpp converter -> GGUF, resumable, without writing a pruned safetensors checkpoint. Library: `src/edgecoder/flagship/stream_gguf.py`. |

Synthetic test checkpoints: `src/edgecoder/flagship/synthetic_v41.py` (tiny, V4.1 tensor layout,
`random` or exact-`tied` routers, masked-control helper). Offline tests: `tests/test_stream_gguf.py`
(the gguf-py writer test runs when `LLAMA_CPP_DIR` points at the checkout).

## Commands

```bash
# sparse, blobless checkout at the pin (~35 MB working tree)
git init llama.cpp && cd llama.cpp && git remote add origin https://github.com/ggml-org/llama.cpp
git fetch --depth 1 --filter=blob:none origin 96ffc6887ffc1661383339799b5ec9133230cc09
git sparse-checkout init --no-cone   # CMakeLists.txt cmake/ include/ src/ common/ vendor/ gguf-py/
                                    # conversion/ convert_hf_to_gguf.py ggml/{CMakeLists.txt,cmake,include,src/*.c*,src/*.h,src/ggml-cpu,src/ggml-metal}
git checkout FETCH_HEAD && git apply /path/to/scripts/lcpp/patches/000{1,2}-*.patch

# CPU-only static libllama (Metal on a Mac: -DGGML_METAL=ON, and also apply 0003)
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DLLAMA_BUILD_COMMON=OFF \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF \
  -DLLAMA_BUILD_APP=OFF -DLLAMA_OPENSSL=OFF -DGGML_METAL=OFF
ninja -C build llama
g++ -O2 -std=c++17 -Iinclude -Iggml/include scripts/lcpp/dump_logits.cpp build/src/libllama.a \
  build/ggml/src/libggml.a build/ggml/src/libggml-cpu.a build/ggml/src/libggml-base.a -fopenmp -lpthread -ldl -o dump_logits

# pruned-vs-masked on a synthetic checkpoint
python -c "from edgecoder.flagship.synthetic_v41 import *; build_tiny_v41('full', '<dir with 1214 tokenizer.json>')"
python scripts/prune_v41.py build --keep keep.json --source-dir full --out pruned && cp full/tokenizer*.json pruned/
python -c "import json; from edgecoder.flagship.synthetic_v41 import mask_router_bias as m; \
  m('full', 'masked', {int(k): v for k, v in json.load(open('keep.json'))['layers'].items()})"
python convert_hf_to_gguf.py masked --outfile masked.gguf --outtype bf16
python convert_hf_to_gguf.py pruned --outfile pruned.gguf --outtype bf16
./dump_logits masked.gguf masked.bin "<ids>" 16 1
DUMP_REF=masked.bin ./dump_logits pruned.gguf - "<ids>" 16 1     # prints rows_bit_identical=..

# real checkpoint, streamed (no local copy of the source): Engram table once, pruned model per keep set
python scripts/lcpp/v41_stream_gguf.py --llama-cpp llama.cpp --keep keep.json --drop-vision --mode ple-only --outfile engram-bf16.gguf
python scripts/lcpp/v41_stream_gguf.py --llama-cpp llama.cpp --keep keep.json --drop-vision --mode no-ple   --outfile pruned-no-ple.gguf
python scripts/lcpp/v41_stream_gguf.py --llama-cpp llama.cpp --keep keep.json --drop-vision --mode dspark   --outfile dspark.gguf
python scripts/lcpp/v41_stream_gguf.py ... --plan-only            # exact GGUF sizes, no data written
# rerun the same command after an interruption: journalled tensors are skipped and not re-read
```

Runtime use: `llama-server -m pruned-no-ple.gguf --ple engram-bf16.gguf -md dspark.gguf --spec-type draft-dspark`.
`--ple`/`--shard` is at `common/arg.cpp:3052` ("paths may live anywhere, including on different
drives"); the table tensor is created `TENSOR_READ_LAZY` (`src/models/deepseek41.cpp:163`);
`--spec-type draft-dspark` at `common/arg.cpp` L372-L408. The `-md` pairing with a DSpark GGUF was
not run here.

## Equivalence contract

A pruned GGUF reproduces the masked full model (removed experts' selection bias = -inf) bit for bit
when (1) top-k breaks exact ties by the lower index (patch 0001 on CPU; fused Metal kernel; 0003 for
the unfused Metal path), and (2) the router GEMM result per expert does not depend on the number of
router rows. llama.cpp keeps the router in F32; summation of the k expert outputs follows the top-k
slot order (descending score), which renumbering preserves. llama.cpp is therefore not bit-identical
to the reference `inference/model.py` (ascending-id accumulation), only pruned == masked within one
engine and backend.
