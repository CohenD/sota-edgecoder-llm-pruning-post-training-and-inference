---
name: routing-experiment
description: Run a pruning or adaptive-routing comparison (policies, expert masks) against the native model with fidelity metrics. Use for active-k elasticity, adaptive policies, domain keep-sets.
---

# routing-experiment

## Steps
1. **Pre-register.** Fill in `experiments/E###/README.md` from `experiments/TEMPLATE.md`:
   hypothesis, baseline (`NativeTopK`), variants, metrics, the decision rule, and the held-out
   split.
2. **Configure.** Write `configs/experiments/<id>.yaml` with the policies (`PolicyConfig` names
   and params) and the masks (criterion, keep ratio, calibration source).
3. **Run.** Use a single shared pass over the weights:
   ```python
   StreamedCausalLM.run(ids, variants=..., before_layer=...)
   ```
   Alternatively loop over policies with `ctrl.set_policy`.
4. **Measure** fidelity against the native reference (`edgecoder.eval.fidelity`):
   `kl_mean`, `kl_p95`, `top1_agree`, ΔNLL ± SE. Also record usage: mean active experts, routing
   mass kept, union curve.
5. **Compare at matched cost** (equal mean active experts or equal union), not at equal nominal
   k.
6. **Write up** in `private/results/<id>.md`: tables, interpretation, negative results,
   threats to validity.

## Smoke first
```bash
python scripts/run_e001.py <config> --smoke
```
