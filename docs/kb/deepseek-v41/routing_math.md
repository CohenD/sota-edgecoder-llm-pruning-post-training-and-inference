# Routing math (MoE gate) of DeepSeek-V4.1-Flash-1214

Sources:
- `inference/model.py`, `config.json` and `tensors.json` at revision
  `1589ebaad349c28fa53ee02584ff0b48c1728522`.
- Line numbers refer to the pinned files.
- **INFERRED** marks reasoning that goes beyond what the source says.

## 1. Configuration that controls routing

| quantity | value | source |
|---|---|---|
| routed experts per backbone layer | 384 | `config.json:n_routed_experts`; `inference/config.json:n_routed_experts` |
| active routed experts (k) | 6 | `config.json:num_experts_per_tok`; `inference/config.json:n_activated_experts` |
| shared experts | 1 (asserted) | `config.json:n_shared_experts`; `inference/model.py:L888` |
| scoring function | `sqrtsoftplus` | `config.json:scoring_func`; `inference/config.json:score_func` |
| top-k method | `noaux_tc`. The code does not read this key: selection-only bias is hard-coded | `config.json:topk_method`; `inference/model.py:L823-L825` |
| renormalise top-k | true | `config.json:norm_topk_prob`; code default `inference/model.py:L68` (absent from `inference/config.json`) |
| routed scaling factor | 1.5 | `config.json:routed_scaling_factor`; `inference/config.json:route_scale` |
| gate temperature | 1.0 (code default; in neither config) | `inference/model.py:L67` |
| expert groups (`n_group` / `topk_group`) | **none.** No such key in either config, and no grouping code in `Gate` | `config.json` (grep), `inference/model.py:L794-L829` |
| DSpark stages | 128 experts, k = 3 | `config.json:dspark_n_routed_experts`, `config.json:dspark_num_experts_per_tok`; `inference/model.py:L142-L149` |
| gate weight | BF16 [384, 5120] (DSpark: [128, 5120]) | `tensors.json:layers.0.ffn.gate.weight`, `tensors.json:mtp.0.ffn.gate.weight` |
| selection bias (text) | F32 [384] (DSpark: [128]) | `tensors.json:layers.0.ffn.gate.bias` |
| selection bias (image tokens) | F32 [384] (DSpark: [128]) | `tensors.json:layers.0.ffn.gate.bias_vl` |

Expert counts per layer come from `ModelArgs.get_moe_config` (`inference/model.py:L142-L149`):
- backbone layers (id < 40) get (384, 6)
- DSpark layers (ids 40–42) get (`dspark_n_routed_experts` or 384, `dspark_n_activated_experts` or 6),
  which is (128, 3) here

## 2. Exact gate computation

`Gate.forward` (`inference/model.py:L811-L829`), quoted:

```python
scores = linear(x.float(), self.weight.float()) / self.gate_temp       # L813  fp32 logits [n, E]
if self.score_func == "softmax":   scores = scores.softmax(dim=-1)     # L814-L815
elif self.score_func == "sigmoid": scores = scores.sigmoid()            # L816-L817
else:                              scores = F.softplus(scores).sqrt()   # L818-L819  <- used here
bias = self.bias
if image_mask is not None and self.bias_vl is not None:
    bias = torch.where(image_mask.unsqueeze(-1), self.bias_vl, bias)    # L820-L822
indices = (scores + bias).topk(self.topk, dim=-1)[1]                    # L824  select with bias
weights = scores.gather(1, indices)                                     # L825  weight without bias
if self.norm_topk_prob and self.topk > 1:
    weights /= weights.sum(dim=-1, keepdim=True) + 1e-20                # L826-L827
weights *= self.route_scale                                             # L828
return weights, indices                                                 # L829
```

In math, for a token whose FFN input is v = ffn_norm(hc_pre(·)) ∈ R^{5120}:

```
z_e   = (W_g v)_e / τ                       e = 1..384, τ = gate_temp = 1, fp32
s_e   = sqrt( softplus(z_e) ) = sqrt( ln(1 + exp(z_e)) )      ∈ (0, ∞)
S     = TopK_e ( s_e + b_e , k = 6 )        b = gate.bias (text) or gate.bias_vl (image span)
w_e   = 1.5 · s_e / ( Σ_{e' ∈ S} s_{e'} + 1e-20 )   for e ∈ S;   w_e = 0 otherwise
```

Notes on the dtype and numerics:
- The whole gate runs in **fp32**. `x.float()` and `self.weight.float()` select the plain `F.linear`
  branch of `linear()` (`inference/model.py:L206-L207`), and the bias is an fp32 parameter
  (`inference/model.py:L808`).
- `F.softplus` uses PyTorch defaults (β = 1, threshold 20). **INFERRED**: the code passes no
  arguments, so the defaults apply.
- The normalisation epsilon is 1e-20 "not norm_eps, matches training" (comment
  `inference/model.py:L827`).
- The weights are returned in fp32. `MoE.forward` multiplies them into the expert's fp32 intermediate
  (`inference/model.py:L902`, `inference/model.py:L851-L852`).
- After normalisation, **the routed weights sum to exactly 1.5** (up to 1e-20), whatever the scores are,
  provided k > 1.

**Bias used for selection vs weighting.** The bias steers only *which* experts are chosen. The weights
come from the unbiased scores. The docstring says so (`inference/model.py:L795-L796`), as does the
comment "the bias picks experts but does not scale them" (`inference/model.py:L823`).

**Image tokens.** `bias_vl` replaces `bias` for tokens inside an image span (training
`noaux_tc_for_vl`, docstring `inference/model.py:L796`). For text-only input, `image_mask` is None
(`inference/model.py:L1252`), so only `bias` is used.
- DSpark stages always pass `image_mask = None`: "drafts are text: no VL bias"
  (`inference/model.py:L1129`).

## 3. Expert evaluation and combination with the shared expert

`MoE.forward` (`inference/model.py:L891-L906`):

```python
x = x.view(-1, self.dim)
weights, indices = self.gate(x, image_mask_flat)                     # L894
y = torch.zeros_like(x, dtype=torch.float32)                         # L895  fp32 accumulator
counts = torch.bincount(indices.flatten(), minlength=E).tolist()     # L896  (host sync)
for i in range(self.experts_start_idx, self.experts_end_idx):        # L897  this rank's experts
    if counts[i] == 0: continue
    idx, top = torch.where(indices == i)                             # L901
    y[idx] += expert(x[idx], weights[idx, top, None])                # L902
if world_size > 1: dist.all_reduce(y)                                # L903-L904  fp32
y += self.shared_experts(x)                                          # L905  weight 1, not routed
return y.type_as(x).view(shape)                                      # L906  -> bf16
```

`Expert.forward` (`inference/model.py:L843-L853`) applies the routing weight to the **intermediate
activation, before the down projection**:

```
g  = min(W1 v, 10);   u = clip(W3 v, -10, 10)        # fp32 after FP8×FP4 GEMMs (L845-L849)
h  = SiLU(g) ⊙ u                                    # L850
h  = w_e · h                                        # L851-L852
out_e = W2 (h.to(bf16))                             # L853  (W2 input is FP8-quantised inside linear())
```

So the block output is

  MoE(v) = Σ_{e ∈ S} W2_e( w_e · SiLU(min(W1_e v, 10)) ⊙ clip(W3_e v, ±10) ) + Shared(v),

and Shared(v) has the same form with weight 1 (`inference/model.py:L889`, `inference/model.py:L905`).
- The shared expert is replicated on every rank. It is added after the routed all-reduce, so it is
  counted once.
- Total routed mass is 1.5; shared mass is 1.
- **INFERRED**: w_e is applied before W2's dynamic FP8 activation quantisation (per-32 power-of-two
  scales, `inference/model.py:L186-L195`). Changing w_e changes the quantisation grid of W2's input
  slightly. Mathematically it equals scaling the expert output, but it is not bit-identical.

Tensor-parallel layout:
- Experts are split by contiguous index range: rank r owns [r · E/ws, (r+1) · E/ws)
  (`inference/model.py:L869-L887`).
- `convert.py` writes the same split (`inference/convert.py:L129-L134`).
- E must be divisible by world_size (`inference/model.py:L865-L867`; `inference/convert.py:L97`).

## 4. Hash or fixed routing layers

**None in this checkpoint or code.** Every one of the 40 backbone layers and the 3 DSpark stages uses
the learned `Gate`:
- `Block` always builds `MoE`, and `MoE` always builds `Gate` (`inference/model.py:L931`,
  `inference/model.py:L873`).
- `tensors.json` has `ffn.gate.weight` / `bias` / `bias_vl` in all 40 layers and in all 3 `mtp.*` stages.
- `convert.py` treats `tid2eid` / `tie2eid` as special names (`inference/convert.py:L117`). No tensor
  with these names exists in `tensors.json` (script search: 0 hits), and `model.py` never references
  them.
  - **INFERRED**: the names suggest token-id→expert-id tables, i.e. hash routing, in some related
    checkpoint family. Not applicable here (see `open_questions.md`).

## 5. Pseudo-code mirroring the source (one backbone layer, one token)

```python
# inputs: X [4, 5120] hc stream after attention (Y in arch doc), a_pre [4] from attention-time mixes
v      = rmsnorm(sum_j a_pre[j] * X[j], ffn_norm.weight, eps=1e-20)        # model.py:L992-L993
z      = v.float() @ gate.weight.float().T                                  # model.py:L813   [384]
s      = sqrt(softplus(z))                                                  # model.py:L819
b      = gate.bias            # gate.bias_vl if token in image span          # model.py:L820-L822
S      = topk(s + b, 6).indices                                             # model.py:L824
w      = s[S] / (s[S].sum() + 1e-20) * 1.5                                  # model.py:L825-L828
y      = zeros(5120, fp32)
for e, we in zip(S, w):                                                     # model.py:L897-L902
    g = clamp(fp4_linear(v, W1[e]).float(), max=10)
    u = clamp(fp4_linear(v, W3[e]).float(), -10, 10)
    y += fp4_linear((we * silu(g) * u).bf16(), W2[e])
y += shared(v)                                                              # model.py:L905
out = y.bf16()                                                              # model.py:L906
# then hc_post: X_next[k] = f_post[k]*out + sum_j f_C[j,k]*X[j]             # model.py:L995, L964-L968
```

## 6. Implications for changing k or removing experts (all INFERRED)

1. **Renormalisation happens automatically, after selection.** Because `norm_topk_prob` is applied to
   whatever k slots are selected (`inference/model.py:L826-L827`), lowering k for a layer, e.g. by
   setting `Gate.topk = 4`, still yields routed weights that sum to 1.5. The relative mass concentrates
   on fewer experts. To keep the trained "total routed mass = 1.5" invariant, renormalise over the
   experts you keep. This is what the code does by default.
2. **k = 1 is a discontinuity.** The guard `self.topk > 1` (`inference/model.py:L826`) skips
   normalisation for k = 1. The single weight is then 1.5 · sqrt(softplus(z_e)), unbounded and
   input-dependent, rather than 1.5. Any top-1 experiment must decide explicitly whether to force
   w = 1.5, which matches the k ≥ 2 semantics.
3. **Mask removed experts before top-k, not after.** To prune expert e:
   - Set its selection score to −∞ in `scores + bias`, or equivalently drop its row from `gate.weight`
     and `bias`, *before* `topk` (`inference/model.py:L824`).
   - The next-best expert then fills the slot, and the renormalisation at L826–L827 restores the 1.5
     sum.
   - Zeroing a weight *after* selection leaves the slot empty, and the remaining weights would sum to
     less than 1.5 unless you renormalise again.
   - The transformers-5 MoE convention used in this repository (CLAUDE.md: inactive slot = duplicate
     top-1 index with weight 0)
     corresponds to "zero after selection". Combine it with an explicit renormalisation over the
     active slots if the 1.5 invariant is wanted.
4. **Physically deleting experts** (shrinking E):
   - Remap `gate.weight` rows, `gate.bias` and `gate.bias_vl` in the same order as the experts.
   - `indices` are absolute expert ids within the layer (`inference/model.py:L896-L901`).
   - E must stay divisible by world_size (`inference/model.py:L865`). `convert.py` asserts the same
     (`inference/convert.py:L97`) and infers E from the maximum expert index in the names
     (`inference/convert.py:L67-L77`). Non-contiguous ids would therefore be mis-counted, so renumber
     contiguously.
5. **The selection bias was trained for the full expert set.** `gate.bias` is a load-balancing
   correction (`noaux_tc`, `config.json:topk_method`). After pruning, the surviving biases no longer
   balance anything. They still only affect selection, not weights. Consider re-estimating or zeroing
   them as an ablation.
6. **The shared expert is untouched by routing changes.** It always contributes with weight 1
   (`inference/model.py:L905`). Pruning routed experts never removes the shared-expert path.
7. **DSpark experts are independent.** Changing backbone k or E does not affect `mtp.*`, which reads
   `dspark_*` counts (`inference/model.py:L146-L149`).
   - Pruning the backbone changes the hidden states that DSpark consumes (layers 37–39). It also
     changes the main-model distribution that drafts would be verified against.
8. **Dynamic, per-token k.** The reference gate uses a fixed `self.topk` per layer. A per-token k needs
   its own masking plus renormalisation over each token's active slots, so the routed sum stays 1.5
   unless a different scale is intended.
9. **Image tokens use `bias_vl`.** Any expert pruned on text statistics must also be removed from
   `bias_vl`, or excluded from selection, when images are present.

## 7. Physical pruning: which tensors are expert-indexed (added in KB 1.3.0)

Verified by a script over the headers of all 48 shards (`tensors.json`):
- **Per-expert tensors.** Exactly 6 per routed expert: `ffn.experts.E.w{1,2,3}.weight` (I8 packed
  FP4) and `ffn.experts.E.w{1,2,3}.scale` (F8_E8M0).
  - Backbone: 15,360 experts × 6.
  - DSpark: 384 experts (3 × 128) × 6.
  - No other tensor name contains `experts.` apart from `shared_experts`.
- **Expert-indexed non-expert tensors.** Only `ffn.gate.weight` (BF16 [384, 5120]),
  `ffn.gate.bias` (F32 [384]) and `ffn.gate.bias_vl` (F32 [384]) in each backbone layer. The DSpark
  stages have the same three with dimension 128.
  - The only other tensor with a 128-sized dimension under `mtp.*` is `attn.wo_a.scale`
    [256, 128], which is attention, not expert-indexed.
- **Expert count in the configs.** The reference has one count for all backbone layers:
  - `ModelArgs.n_routed_experts` (`inference/model.py:L63`)
  - `get_moe_config` (`inference/model.py:L142-L149`)
  - used by `Gate` (`inference/model.py:L800-L809`) and `MoE` (`inference/model.py:L862-L885`)

  `inference/convert.py` infers the count as the maximum expert index + 1, separately for the
  backbone and for `mtp.*` (`inference/convert.py:L67-L77`).
  - **INFERRED:** a checkpoint with a different expert count per layer needs a per-layer count in
    the config, plus a matching `get_moe_config` change, or padding to a uniform count.
- **Accumulation order.** `MoE.forward` adds expert outputs into an fp32 buffer in ascending expert
  id (`inference/model.py:L896-L902`).
  - **INFERRED:** renumbering kept experts in ascending original-id order keeps that order, which
    a bit-identical pruned-vs-masked comparison needs.
