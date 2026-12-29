# Research agenda (public overview)

The project studies how far a frontier MoE coding model can be specialized and compressed for one
consumer machine. It also asks which combination of techniques gives the best coding quality per
unit of memory capacity and bandwidth. Detailed hypotheses, priorities and results are kept
private until published.

| Workstream | Question |
|---|---|
| A. Domain expert pruning | Which experts can a coding/agentic workload lose, and how should keep-sets be calibrated? |
| B. Adaptive active experts | How many experts does each token need, and can that be decided at runtime? |
| C. Runtime modes | Can one artifact serve Fast / Balanced / Max quality-speed trade-offs? |
| D. Mixed precision | Where should bits be spent across experts, attention and memories? |
| E. Residency and offload | What must stay in fast memory, and what can stream from SSD? |
| F. Engram placement | What does the n-gram memory contribute to coding, and where should it live? |
| G. Speculative decoding | How do pruning, active-k and quantization interact with the built-in drafter? |
| H. Post-training | What is the cheapest way to recover capability lost to compression? |
| I. Inference systems | Kernels, KV-cache layout and scheduling for long contexts on unified memory |
| J. Multi-agent serving | Aggregate useful throughput across concurrent coding agents |

Method: proxy models first (CPU-feasible, same router family), then single-GPU validation, then
the flagship. Each step is gated by pre-registered decision rules.
