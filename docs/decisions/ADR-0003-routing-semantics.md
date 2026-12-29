# ADR-0003: Explicit routing semantics for reduced-expert policies

**Status:** accepted (2026-12-16)

## Context
"Use fewer experts" is under-specified. Three choices change results (2609.04575, 2610.41366):
- whether surviving weights are renormalized
- which experts are kept: by selection score (bias included) or by gate weight
- how the routed scaling factor is applied

## Decision
Every `RoutingPolicy` declares:
- `renorm` (renormalize over kept experts, vs keep the native normalizer = "drop")
- `order_by_weight`
- its rule for choosing k

Inactive slots carry the top-1 index with weight 0, so tensor shapes stay static and the
stock expert kernels work unchanged. `NativeTopK` must reproduce the stock model exactly
(tested on qwen3_moe, olmoe and deepseek_v3).

## Consequences
- Policies are comparable across router families.
- Measured cost uses active experts and routing mass, not the padded shape.
