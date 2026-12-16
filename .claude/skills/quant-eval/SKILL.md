---
name: quant-eval
description: "Evaluate a quantization or mixed-precision configuration: effective bits including scales, quality vs native on held-out code, memory and bandwidth impact."
---

# quant-eval

## Steps
1. **Specify the scheme:**
   - format (MXFP4, Q4_K, IQ2, ...)
   - group size and scale dtype
   - which tensors are covered (experts, attention, embeddings)
   - effective bits per weight including scales
2. **Measure quality** against the native-precision reference, on the same held-out windows
   used for routing experiments (`edgecoder.eval.fidelity`). Add task metrics once screening
   passes.
3. **Update the feasibility model.** Add a `precision_profiles` entry in
   `configs/models/<model>.yaml`, then rerun `edgecoder-feasibility` for memory and tok/s
   impact.
4. **Report interactions.** Quantization together with pruning or lower k: measure the combined
   effect directly. Do not add separate deltas.
