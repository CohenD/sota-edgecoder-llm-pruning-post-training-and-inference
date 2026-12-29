# Text-only deployment: what exists, what can be dropped, what cannot

Sources:
- `inference/model.py`, `inference/vision.py`, `inference/generate.py`, `config.json`,
  `inference/config.json`, `README.md` and `tensors.json` at revision
  `1589ebaad349c28fa53ee02584ff0b48c1728522`.
- The V4.1 tech report and the Flash model card for §3. Citation forms are defined in
  `papers_and_reports.md` ("tech report p.N L…") and `flash_vs_1214.md` (`[HFLASH]`).
- **INFERRED** marks reasoning that goes beyond what the source states.

## 1. Vision / multimodal components present

**Config keys:**
- `config.json:image_token_id` = 129264.
- `config.json:vision_config`:
  - `model_type` deepseek_v41_vision
  - 32 layers, hidden 1024, 16 heads, intermediate 2816
  - patch 14, rope_theta 10000, downsample_ratio 3
  - max_image_tokens 1024, min_pixels 295936
- `inference/config.json`: `vision_n_layers` 32, `vision_dim` 1024, `vision_n_heads` 16,
  `vision_inter_dim` 2816, `vision_patch_size` 14, `vision_downsample_ratio` 3,
  `vision_max_n_token` 1024, `vision_min_pixels` 295936, `vision_max_wh_ratio` null,
  `vision_rope_theta` 10000, `image_token_id` 129264.
- The model card is tagged `pipeline_tag: image-text-to-text` (`README.md:L4`).

**Tensors** (`tensors.json`; script totals):

| group | names (B = 0..31) | dtype | shapes | count | bytes |
|---|---|---|---|---|---|
| ViT patch embed | `vision.patch_embed.proj.weight` / `.bias` | BF16 | [1024, 588] / [1024] | 2 | 1,206,272 |
| ViT blocks | `vision.blocks.B.attn.wqkv.weight` / `.bias` | BF16 | [3072, 1024] / [3072] | 64 | |
| | `vision.blocks.B.attn.wo.weight` / `.bias` | BF16 | [1024, 1024] / [1024] | 64 | |
| | `vision.blocks.B.mlp.w1.weight` | BF16 | [5632, 1024] | 32 | |
| | `vision.blocks.B.mlp.w2.weight` | BF16 | [1024, 2816] | 32 | |
| | `vision.blocks.B.norm1.weight`, `norm2.weight` | BF16 | [1024] | 64 | |
| ViT final norm | `vision.norm.weight` | BF16 | [1024] | 1 | |
| aligner | `aligner.w1.weight` / `.bias` | BF16 | [5120, 9216] / [5120] | 2 | |
| | `aligner.w2.weight` / `.bias` | BF16 | [5120, 5120] / [5120] | 2 | |
| image delimiters | `image_start`, `image_end`, `image_newline` | BF16 | [5120] | 3 | 30,720 |
| **vision + aligner + delimiters** | | | | 266 | **970,536,960 B (0.904 GiB), 485.3M params** |
| image routing bias | `layers.L.ffn.gate.bias_vl` [384] (40), `mtp.S.ffn.gate.bias_vl` [128] (3) | F32 | | 43 | 62,976 B |

Readings of the shapes, confirmed in `inference/vision.py` at the pinned revision (git blob oid
77af0bde, identical in Flash, 1017 and 1214; `flash_vs_1214.md` §2):
- 588 = 3 · 14², a linear patch projection (`inference/vision.py:L37-L43`).
- 5632 = 2 · 2816, a fused gate/up SiLU-gated MLP (`inference/vision.py:L63-L71`).
- 9216 = 9 · 1024, a 3×3 `unfold` patch merge (`vision_downsample_ratio` = 3) before the two-layer
  GELU aligner MLP (`inference/vision.py:L106-L119`).
- No positional-embedding tensor: the ViT uses 2D RoPE and full bidirectional attention over one
  image (`inference/vision.py:L8-L15`, `inference/vision.py:L54-L60`, `inference/vision.py:L87-L88`).

**Code paths:**
- `Transformer.__init__` builds `ViT`, `Aligner` and the three delimiter parameters only when
  `vision_n_layers > 0` (`inference/model.py:L1218-L1225`, `inference/model.py:L138-L140`).
- `Gate` creates `bias_vl` only when vision is enabled (`inference/model.py:L809`).
- Image features overwrite token embeddings inside the prompt's image span
  (`inference/model.py:L1231-L1242`, `inference/model.py:L1257-L1259`).
- Image-span tokens:
  - use `bias_vl` for routing (`inference/model.py:L820-L822`)
  - get no Engram contribution and break n-grams (`inference/model.py:L1253-L1254`;
    `inference/engram.py:L164-L174`)
- `model.py` imports `vision` (`Aligner`, `ViT`) and `image_processor` constants at module level
  (`inference/model.py:L11`, `inference/model.py:L21`).
- `generate.py` imports `image_processor` and `../encoding` (`inference/generate.py:L14-L26`).
- `vision.py`, `image_processor.py` and `encoding/` are part of the pinned revision. Only `vision.py`
  is read in this file (above); `image_processor.py` and `encoding/` are not mapped here.

## 2. What can be dropped for a text-only coding deployment

| component | drop? | evidence | saving |
|---|---|---|---|
| ViT + aligner + delimiters | **yes** | Used only if `images` is passed (`inference/model.py:L1257-L1259`). Text prompts never reach `merge_image_embeddings`. | 970,536,960 B (0.90 GiB) |
| `gate.bias_vl` (43 tensors) | **yes** | Used only when `image_mask` is not None (`inference/model.py:L820-L822`). For text, `token_types` is None, so `image_mask` is None (`inference/model.py:L1252`). DSpark never passes it (`inference/model.py:L1129`). | 62,976 B |
| DSpark / MTP stages (`mtp.*`) | **yes, for plain AR decoding** | `forward` never runs `self.mtp` (`inference/model.py:L1244-L1275`). `generate.py` never calls `forward_spec` (`inference/generate.py:L68-L79`; `inference/model.py:L129-L130`). `dspark_block_size = 0` skips building them (`inference/model.py:L1212`). | 7,932,874,632 B (7.39 GiB) |
| Engram (tables + projections at layers 1, 14) | **no** (offload instead) | In the main residual path of every forward (`inference/model.py:L1265-L1266`), with no switch to disable it when weights exist. Masked only for image tokens. | (would be 188.8 GiB tables + 0.29 GiB projections) |
| compressor / indexer (layers 2, 8, 14, 20, 24, 28, 32, 36) | **no** | They produce the shared long-range KV, index keys and top-k sets consumed by later layers (`inference/model.py:L740-L764`, `inference/model.py:L1169-L1183`). | |
| shared experts, hc params, attn sinks, norms | **no** | Unconditional in every block (`inference/model.py:L905`, `inference/model.py:L983-L996`, `inference/kernel.py:L382-L383`). | |

**INFERRED: mechanics of dropping.**
1. Set `vision_n_layers: 0` in the runtime config. `ViT`, `Aligner`, delimiters and `bias_vl` will not
   be built.
2. Remove the matching tensors from the converted shards. `safetensors.torch.load_model`
   (`inference/generate.py:L135`) is strict by default, so leftover `vision.*` / `aligner.*` /
   `image_*` / `bias_vl` keys would be reported as unexpected.
3. For DSpark, set `dspark_block_size: 0` and remove `mtp.*`.
4. Keep `compress_ratios` at 43 entries. It is indexed by layer id, and the MTP entries are simply
   unused.
5. Stub or keep the `vision` and `image_processor` modules. They are imported unconditionally
   (`inference/model.py:L11`, `inference/model.py:L21`).
6. Keep the tokenizer. It is required to build the Engram token map, with the 99,092-class assertion
   (`inference/model.py:L1200-L1203`; `inference/engram.py:L145-L146`).

Resulting text-only sizes (script):
- with Engram and DSpark: 509,315,486,040 B (474.34 GiB)
- with Engram, without DSpark: 501,382,611,408 B (466.95 GiB)
- without the Engram *tables* too (not a supported configuration; quality unknown): ≈ 278.1 GiB

**Engram is the big lever, but it is a model change, not a free removal.**
- **INFERRED**: its addressing depends only on token ids (`inference/engram.py:L159-L184`), so the
  correct low-cost option is offloading the tables to host RAM or NVMe with prefetch (`engram.md` §7).
- Dropping it is an ablation whose quality cost must be measured.

**DSpark trade-off.** Dropping it forfeits speculative decoding. The official code has no verification
loop anyway (`dspark_mtp.md`).

**What text-only removal does not touch.** It removes the image path (ViT, aligner, delimiters,
`bias_vl`) and optionally the DSpark stages. It removes no layer of the 40-layer language stack. The
"encoder" in the tech report's Causal Encoder-Decoder is layers 0–19 of that stack, not the vision
encoder (§3).

## 3. "Causal encoder-decoder": what it means here

**Verified, in the tech report's sense. It is not a seq2seq encoder-decoder with cross-attention.**

**What the report and the card say.**
- The V4.1 tech report names the architecture **Causal Encoder-Decoder (CED)**, inspired by YoCo
  (tech report p.1 L14-L15, p.4 L135-L137, p.9 L379-L388).
- The 40 layers are "a causal encoder and a decoder, each with 20 layers" (tech report p.7
  L292-L293, p.7 L314-L315, pp.21-22 L1093-L1098). Zero-indexed, that is encoder = layers 0–19 and
  decoder = layers 20–39 (INFERRED from "bottom L/2 layers", p.9 L389-L390, with L = 40).
- For global attention, decoder KV entries "are not derived from their respective hidden states" but
  "projected directly from the hidden state of the (L/2)-th layer" (tech report p.9 L389-L398).
  Combined with CSA2, "the decoder layer assigned to Full Mode computes its own global KV from the
  hidden state of the (L/2)-th layer, i.e. the last layer of the causal encoder" (tech report p.11
  L544-L546).
- Sliding-window KV stays layer-wise in every layer, decoder included (tech report p.9 L400-L402).
- The Flash model card says the same ([HFLASH]/README.md#L47). The 1214 card does not repeat the
  architecture description, but `config.json` and `inference/model.py` are byte-identical across
  Flash, 1017 and 1214 (`flash_vs_1214.md` §2).

**What the code shows.**
- `config.json:compress_ratios` is 2 for layers 2–19 and 1 for layers 20–39, and
  `config.json:kv_source_layer_ids` = [2, 8, 14, 20]. Layer 20 is therefore the only KV source among
  layers 20–39 (rules: `inference/model.py:L655`, `inference/model.py:L745-L749`).
- Layer 20's compressor (ratio 1: `norm(wkv(x))`, `inference/model.py:L461-L462`) runs on layer 20's
  attention input x = `attn_norm(hc_pre(h))` (`inference/model.py:L985-L987`), where h is the residual
  stream after layer 19. It writes `compress_kv_cache` and publishes it through
  `shared_attn.compress_kv`. Layers 21–39 only read that cache (`inference/model.py:L740-L764`).
- The same latent produces the index keys used by the indexers of layers 20, 24, 28, 32 and 36
  (`inference/model.py:L496-L500`, `inference/model.py:L535-L549`).
- `attn.compressor.*` and `attn.indexer.wk` tensors exist only for layers 2, 8, 14 and 20
  (`tensors.json`; `arch_layer_by_layer.md` §9.2).

**Why it is not a seq2seq encoder-decoder.** "Encoder" and "decoder" name the two halves of one
causal stack. The decoder's long-range keys and values are a function of the encoder's output only.
The evidence:

1. **Architecture declaration:** `config.json:architectures` = `DeepseekV41ForCausalLM`. Neither config
   has encoder-decoder keys (no `is_encoder_decoder`, no `decoder_start_token_id`, no encoder
   sub-config other than `vision_config`).
2. **One stack, no cross-attention:**
   - `Transformer.forward` is embed → 40 `Block`s → collapse → norm → head
     (`inference/model.py:L1244-L1275`). The class docstring says the same
     (`inference/model.py:L1187-L1188`).
   - Backbone blocks receive no extra attention inputs: `layer(h, start_pos, pre_mix, image_mask)`
     with empty `*attn_args` (`inference/model.py:L1270`).
   - `Attention.forward` attends only to its own window ring and the shared compressed cache, both
     built from the same stack's own hidden states (`inference/model.py:L766-L791`).
3. **Every attention is causal:**
   - Window prefill masks future slots (`inference/model.py:L417-L420`).
   - Compressed entries become visible only after the query has passed their group's last token
     (`inference/model.py:L562-L568`).
   - Decode attends only to cache contents up to the current position (`inference/model.py:L421-L424`).
4. **No encoder or decoder tensors:** a case-insensitive search over all 96,085 names in
   `tensors.json` for `encoder`, `decoder`, `cross`, `memory` and `pos_embed` returns 0 hits.

**INFERRED: consequences.**
- **Prefill.** To obtain the decoder's global KV for a prompt token, an engine needs layers 0–19 plus
  layer 20's `hc_pre`, `attn_norm`, compressor and index-key projection. It does not need layers 21–39.
  Only the last window of prompt tokens needs the decoder layers, for their SWA KV ("Decoder SWA
  Bounded Replay", tech report p.9 L405-L411, p.20 L1011-L1028). This is the mechanism behind the
  report's "16B parameters per token during decode but only 8B parameters during prefill" (tech report
  p.1 L14-L16).
- **vLLM implements this.** "Once the last KV-source layer has written every row's KV, it and the
  layers past it (which own only SWA KV) run on each request's last `window` rows only"
  (`vllm-project/vllm@b66b8efa:vllm/models/deepseek_v41/decoder_replay_layers.py:L3-L13`).
- **The reference does not.** `Transformer.forward` runs all 40 blocks over every prompt token
  (`inference/model.py:L1264-L1270`), which is the exact, non-replayed computation. The report calls
  bounded replay approximate but says post-training simulates it (tech report p.20 L1022-L1028).
- **KV reuse.** The whole decoder shares one ratio-1 cache written by layer 20: 356 B/token packed,
  1,280 B/token in the reference (`kv_cache_and_attention.md` §5).
- **Layer removal.** Layer 20's compressor is the single producer of long-range KV for half the
  network, and every encoder layer shapes its input. It must not be pruned or perturbed lightly (see
  `arch_layer_by_layer.md` §8).
- **Vision is unrelated.** The vision tower is a separate image encoder whose output is spliced into
  token embeddings (`inference/model.py:L1231-L1242`). The inference README calls it "the vision
  encoder and aligner" (`inference/README.md:L4`). It has nothing to do with CED.
