# Known limitations of the current tooling

- **No transformers support for the flagship.** `transformers` 5.27.1 has `deepseek_v4` but not
  `deepseek_v41`. Experiments that need the flagship's forward pass will use vLLM/SGLang/
  llama.cpp/MLX, or a port of the reference `inference/model.py`. The routing patch currently
  targets HF-style MoE blocks.
- **Streamed executor scope.** `runtime/streamed.py` supports standard decoder layers with full
  causal attention and the HF rotary interface. It does not yet support hyper-connections,
  compressed sparse attention, Engram or KV-cache decoding. It is a profiling and fidelity
  tool, not a serving runtime.
- **Proxy-model generalization.** The CPU proxy (GigaChat3.1-10B-A1.8B) has 64 experts top-4
  with sigmoid routing. The flagship has 384 experts top-6 with sqrt-softplus routing. Elasticity,
  locality and domain-overlap measurements may not transfer quantitatively.
- **Fidelity is not task quality.** KL, top-1 agreement and ΔNLL screen variants. Claims need
  execution-based coding benchmarks.
- **Feasibility model:**
  - roofline with calibrated efficiency
  - Zipf popularity and a single-parameter locality model of expert unions
  - geometric acceptance for speculative decoding
  - no kernel-level attention model

  It reproduces the available public M5 Ultra measurements within about 15%. It is optimistic
  at 1M context (it predicts higher tok/s than reported for current runtimes). The M5 Ultra
  FP16 throughput is an assumption.
- **KL estimate.** The coarsened top-K + tail KL is a lower bound on the true KL.
- **Remote compute.** Colab CLI authentication needs an interactive OAuth step by the account
  owner. The container is ephemeral and has no keyring, so credentials do not persist across
  sessions (`docs/infra/compute_providers.md`).
