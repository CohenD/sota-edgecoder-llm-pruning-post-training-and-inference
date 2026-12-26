# DSpark draft head ("MTP") of DeepSeek-V4.1-Flash-1214

Sources:
- `inference/model.py`, `inference/generate.py`, `inference/convert.py`, `config.json` and
  `tensors.json` at revision `1589ebaad349c28fa53ee02584ff0b48c1728522`.
- **INFERRED** marks reasoning that goes beyond what the source states.

## 1. Status in the released code

- **Only the forward pass exists.** `ModelArgs` says "dspark draft head. Only the forward pass is
  implemented here -- nothing calls forward_spec, so these are read but the speculative-decoding loop
  itself is out of scope for this repo" (`inference/model.py:L129-L130`).
- `generate.py` calls only `model.forward(...)[0]` (`inference/generate.py:L68-L79`).
- The inference README says "Generation itself is plain autoregressive sampling"
  (`inference/README.md:L6-L7`).
- So **there is no draft verification and no acceptance rule in the provided code.** The only caller of
  `forward_spec` is the self-test (`inference/model.py:L1306-L1312`). It produces drafts and discards
  them.

## 2. Configuration

| key | value | source |
|---|---|---|
| stages | 3 (`num_nextn_predict_layers` / `n_mtp_layers`) | `config.json:num_nextn_predict_layers`; `inference/config.json:n_mtp_layers` |
| draft block size | 5 | `config.json:dspark_block_size` |
| noise (placeholder) token id | 128799 (= `<｜System｜>` in `tokenizer.json`; `prompt_encoding_and_tools.md` §2) | `config.json:dspark_noise_token_id` |
| target layers (hidden-state taps) | [37, 38, 39] | `config.json:dspark_target_layer_ids` |
| Markov head rank | 256 | `config.json:dspark_markov_rank` |
| MoE per stage | 128 routed experts, top-3, plus 1 shared | `config.json:dspark_n_routed_experts`, `config.json:dspark_num_experts_per_tok`; `inference/model.py:L142-L149`, `inference/model.py:L888-L889` |
| attention | `compress_ratios[40..42]` = 0, i.e. window-only; plain RoPE θ = 10000 | `config.json:compress_ratios`; `inference/model.py:L1036`, `inference/model.py:L681-L688` |

The stages are layers with ids 40, 41, 42 (= `n_layers + stage`), built only when `dspark_block_size` is
non-zero (`inference/model.py:L1210-L1216`).

## 3. Tensors (`tensors.json`, namespace `mtp.{0,1,2}`)

Every stage has a backbone-like block:
- `attn.{wq_a, wq_b, wkv, wo_a, wo_b}` + scales, `attn.{q_norm, kv_norm}`, `attn.attn_sink`. Shapes are
  identical to the backbone, e.g. `mtp.0.attn.wq_b.weight` F8_E4M3 [32768, 1280].
- `attn_norm`, `ffn_norm`, `hc_{attn,ffn}_{fn,base,scale}` ([24, 20480] F32, etc.).
- `ffn.gate.weight` BF16 [128, 5120], `ffn.gate.bias` / `bias_vl` F32 [128].
- `ffn.shared_experts.w{1,2,3}` FP8.
- `ffn.experts.{0..127}.w{1,2,3}`, FP4 (I8) with the same shapes as the backbone
  (`mtp.0.ffn.experts.0.w1.weight` I8 [2304, 2560]).

There is no compressor, indexer or Engram (script-verified).

Stage-specific tensors:

| tensor | dtype | shape | where used |
|---|---|---|---|
| `mtp.0.main_proj.weight` / `.scale` | F8_E4M3 / F8_E8M0 | [5120, 15360] / [160, 480] | stage 0 only (`inference/model.py:L1114-L1117`) |
| `mtp.0.main_norm.weight` | BF16 | [5120] | stage 0 |
| `mtp.2.norm.weight` | BF16 | [5120] | last stage (`inference/model.py:L1118-L1121`) |
| `mtp.2.markov_head.embed.weight` | BF16 | [129280, 256] | last stage |
| `mtp.2.markov_head.head.weight` | BF16 | [129280, 256] | last stage. Held as fp32 in memory: `ParallelHead` allocates fp32 (`inference/model.py:L1084`, `inference/model.py:L1008`) |
| `mtp.2.confidence_head.proj.weight` | BF16 | [1, 5376] = [1, 5120 + 256] | last stage. fp32 in memory (`inference/model.py:L1092-L1100`) |

**Shared with the main model:**
- The token embedding and the LM head. `self.mtp[-1].embed = self.embed`;
  `self.mtp[-1].head = self.head` is set for every stage (`inference/model.py:L1215-L1216`).
- `convert.py` drops any `mtp.*.embed.weight` / `mtp.*.head.weight` because "an MTP layer ties its token
  embedding and output head to the backbone's" (`inference/convert.py:L108-L110`). No such tensors exist
  in this checkpoint (script: 0 names skipped).
- Everything else, including attention, experts and hc parameters, is separate per stage.

Bytes (script over `tensors.json`):
- routed experts: 7,219,445,760 B (6.72 GiB, 13.59B params)
- dense parts: 713,428,872 B (0.66 GiB, 0.64B params)
- DSpark total: 7.39 GiB (1.55% of the checkpoint)

## 4. How drafts are produced (`Transformer.forward_spec`, `inference/model.py:L1277-L1285`)

### 4.1 Inputs taken from the main model
- During `Transformer.forward`, for i ∈ {37, 38, 39}, the code records `h.mean(dim=2)`. This is the
  **block-input hc stream averaged over the 4 copies**, taken after any Engram and before the block
  (`inference/model.py:L1267-L1269`).
- The three are concatenated: `main_hidden` ∈ R^{B×S×15360} (`inference/model.py:L1274`).
- The code comment calls this "the attention input of its target layers". Strictly, it is the
  uncollapsed stream mean, not `attn_norm(hc_pre(h, pre_mix))`.

### 4.2 Stage 0 embedding (`DSparkBlock.forward_embed`, `inference/model.py:L1131-L1138`)
```
main_x = RMSNorm( W_main · main_hidden )                   [B, S, 5120]   (L1133)
draft_ids = [ input_id, noise, noise, noise, noise ]       [B, 5], noise = 128799   (L1134-L1135)
x = embed(draft_ids) -> repeat to 4 hc copies              [B, 5, 4, 5120]          (L1136-L1137)
```
`input_ids` is the token just sampled by the main model, shape [B] (self-test `inference/model.py:L1310`).

### 4.3 Each stage (`DSparkBlock.forward` → `Block.forward` with `DSparkAttention`)
- Prefill (`start_pos == 0`): the stage only seeds its window cache with
  `main_kv = RMSNorm(W_kv main_x)` for the last 128 prompt positions, and returns x unchanged
  (`inference/model.py:L1126-L1128`, `inference/model.py:L1046-L1054`).
  - INFERRED: this needs layers 37–39 only for the last 128 prompt tokens, which is consistent with
    the tech report's Decoder SWA Bounded Replay, where decoder layers run only over the last n_win
    prompt tokens (`text_only_and_removal.md` §3).
- Decode (`inference/model.py:L1056-L1077`), with the main model at position `start_pos` (S = 1):
  ```
  main_kv  = RoPE(kv_norm(W_kv main_x), pos = start_pos); FP8 qdq; write ring slot start_pos % 128   (L1041-L1044, L1067)
  q, kv    = from the 5 draft positions, RoPE at positions start_pos+1 … start_pos+5                (L1057-L1064)
  KV set   = [ring (≤128 main positions) ; 5 draft kv]                                               (L1068)
  topk     = for EVERY draft query: all filled ring slots + all 5 draft slots                        (L1022-L1031, L1066)
  o        = sparse_attn(...); inverse RoPE; grouped wo_a; wo_b                                       (L1069-L1077)
  ```
  - **Attention within the draft block is bidirectional.** Every draft query sees all 5 draft positions,
    with no causal mask inside the block (`inference/model.py:L1025-L1031`).
  - The drafter attends to the *projected main-model hidden states* of the last ≤128 positions through
    its own `wkv`. That ring is written from `main_x`, not from the draft tokens.
- FFN: MoE with 128 experts, top-3, plus the shared expert. The image bias is never used
  (`inference/model.py:L1129`).
- hc mixing and the `pre_mix` lag are the same as in the backbone. `forward_spec` restarts `pre_mix` at
  one-hot (`inference/model.py:L1280`).

### 4.4 Last-stage head (`DSparkBlock.forward_head`, `inference/model.py:L1140-L1159`)
```
x      = hc_pre(X, pre_mix)                                  [B, 5, 5120]          (L1147)
logits = head( norm(x) )                                     [B, 5, 129280]  shared main head, fp32   (L1148)
out[0] = input_id
for i in 0..4:                                                                       (L1152-L1156)
    bias_i, e_i  = markov_head(out[i])      # e_i = E_m[out[i]] ∈ R^256 ; bias_i = H_m e_i ∈ R^129280
    logits[i]   += bias_i
    out[i+1]     = sample(logits[i], temperature)
confidence = proj( concat(x, [e_0..e_4]) )                   [B, 5] fp32 scalars (no sigmoid)  (L1157-L1158)
return out [B, 6], logits [B, 5, V], confidence [B, 5]
```
- The transformer pass is parallel over the block, but **sampling is sequential**. A rank-256 bigram
  ("Markov") logit bias, conditioned on the previously drafted token, is added before each sample.
- The confidence head reads the **un-normed** collapsed x (L1147 vs L1148) plus the Markov embeddings.
- Draft sampling uses `args.temperature`, the same as the main model (`inference/model.py:L1113`).
- **INFERRED** position semantics: block slot i holds the token at position start_pos+1+i and predicts
  start_pos+2+i. One step therefore yields 1 main-model token + 5 drafted tokens (positions
  start_pos+2 … start_pos+6), if all were accepted.

## 5. Verification and acceptance

- **Not present in the reference code** (§1). The exact verifier algorithm is not in the released code.
- **What the tech report and the DSpark paper describe** (not code):
  - The confidence head "predicts per-position conditional acceptance probabilities, which are used to
    estimate prefix survival probabilities". A scheduler combines these with profiled engine
    throughput curves to choose the verification length per request (tech report pp.13-14
    L657-L670).
  - The DSpark paper's abstract describes the same "confidence-scheduled verification" from
    "estimated prefix survival probabilities and engine-specific throughput profiles" (arXiv
    2607.05147; `papers_and_reports.md` §1).
  - vLLM's recipe configures `"rejection_sample_method":"block"` with
    `"enable_adaptive_verification":true` (`vllm.md` §2), and the confidence head drives adaptive
    verification there (`vllm.md` §4.6).
- **INFERRED** about what is missing for a real speculative loop:
  - The main-model decode path handles exactly one new token per call (`inference/model.py:L718-L720`,
    `inference/model.py:L476-L480`, `inference/model.py:L564-L568`), and `ParallelHead` returns only the
    last position by default (`inference/model.py:L1012-L1013`). Verifying a 5-token block would need a
    multi-token decode path, with ring-buffer, compressor and indexer handling for S > 1, which the
    reference lacks.
  - The per-token acceptance test is not specified by the reference code. The report and vLLM indicate
    rejection-style verification of a confidence-scheduled prefix length (above); the exact rule DeepSeek
    uses is unknown.
  - The returned per-token `logits` (with the Markov bias added) would be the draft distribution q needed
    for lossless rejection sampling.
  - The `confidence` output is the per-position acceptance estimate described in the report, but the
    reference code never consumes it. Whether the scalar is a logit (no sigmoid is applied, §4.4) is not
    stated.
- Rollback: DSpark writes main-model KV into its ring at slot `start_pos % 128` on every call
  (`inference/model.py:L1067`). Draft KV is never cached; it is recomputed per block. Main-model caches
  are only advanced by accepted tokens through `forward`.

## 6. Cost per draft step (INFERRED arithmetic, batch 1, 5 draft positions)

| part | MACs | weight bytes read (stored dtypes) |
|---|---|---|
| `main_proj` (1 position) | 15,360 × 5,120 = 78.6 M | 78.7 MB |
| 3 × attention projections (5 positions) | 3 × 5 × 126.6 M = 1.90 G | 3 × 126.7 MB = 380 MB (wo_a bf16 in the reference: +101 MB) |
| 3 × MoE, top-3 + shared (5 positions) | 3 × 5 × 4 × 35.4 M = 2.12 G | ≤ 3 × (15 distinct experts × 18.8 MB + 35.4 MB) = 952 MB worst case |
| shared LM head (5 positions) | 5 × 129,280 × 5,120 = 3.31 G | 1.32 GB (bf16; 2.65 GB as held in fp32 by the reference) |
| Markov head (5 sequential) | 5 × 129,280 × 256 = 165 M | 66 MB (132 MB as fp32) |

Two consequences:
- The 5-position LM-head projection is the largest single compute item.
- The shared LM-head read is the largest byte item (1.32 GB bf16, 2.65 GB as fp32 in the reference),
  ahead of the expert reads (≤ 952 MB worst case). If the head read is shared with the main model's
  step, the expert reads dominate what remains.

## 7. What DSpark depends on (for compression work)

- It reads the main hidden states at layers 37–39. Any backbone change (pruning, quantisation, routing)
  shifts its inputs. Its acceptance rate must be re-measured after each change.
- It shares `embed` and `head` with the backbone. Quantising or pruning the head affects both.
- Dropping DSpark is safe for plain autoregressive decoding:
  - `forward` never calls it.
  - Setting `dspark_block_size = 0` skips building it (`inference/model.py:L1212`).
  - This saves 7.39 GiB.

  See `text_only_and_removal.md`.
