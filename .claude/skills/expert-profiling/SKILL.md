---
name: expert-profiling
description: "Profile MoE routing on a model: per-domain expert frequency/mass, expert-union growth, temporal locality, domain overlap. Use to calibrate pruning/residency and the feasibility model's locality parameter."
---

# expert-profiling

## Steps
1. **Pick a model** (proxy or target) and pin its revision.
   - Models larger than RAM: use `edgecoder.runtime.streamed.StreamedCausalLM`.
   - Smaller models: load them directly and attach `RoutingController`.
2. **Build data** with `edgecoder.data.sources.build_sequences(source, tokenizer, n, seq_len, split="calib")`.
3. **Record routing:**
   ```python
   with ctrl.recording_into(store): ...
   ```
   Use `set_tag(domain)` to separate domains.
4. **Compute statistics** with `edgecoder.routing.stats`:
   - `frequency`, `weight_mass`, `experts_for_share`
   - `union_curve` vs `independent_union`, `fit_locality`
   - `js_divergence`, `topm_jaccard`
5. **Save** the raw records (`runs/`, gitignored) and the summary JSONL through
   `edgecoder.tracking.Run`.

The template is `scripts/run_e001.py` stage A.
