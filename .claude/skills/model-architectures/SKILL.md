---
name: model-architectures
description: >-
  Source-grounded architecture cards for open MoE and hybrid models other than DeepSeek-V4.1:
  Qwen4/Qwen3-Next, GLM, Kimi-K2, gpt-oss, Llama 4, MiniMax, Nemotron-H, Granite, Mistral/Mixtral,
  Jamba, Gemma 4, and the CPU proxies GigaChat3.1 and MiniCPM5. Covers config values, router
  scoring and normalisation, shared experts, parameter and byte counts, KV bytes, MTP heads,
  what to slice when removing experts, plus SSM/linear-attention hybrids and other alternatives.
  Use before porting a method across model families or making any claim about these models.
license: Apache-2.0
metadata:
  kb: docs/kb/architectures/
---

# Model architectures (non-DeepSeek)

Read the card; do not answer from memory. Each card pins the checkpoint revision and the
modelling code (transformers `c8096743`, vLLM `2bb0055`) and cites code lines. Labels: verified
fact, INFERRED (arithmetic or reasoning), UNVERIFIED.

| Question | File |
|---|---|
| Compare families at a glance; group routers by scoring/normalisation semantics (transfer of pruning or active-k results) | `docs/kb/architectures/README.md` |
| CPU proxy (deepseek_v3 arch, 64 experts top-4, MLA) | `gigachat3.md` |
| CPU proxy (MiniCPM5 MoE) | `minicpm5-moe.md` |
| Qwen MoE / hybrid linear attention | `qwen4-moe.md`, `qwen3-next.md` |
| GLM MoE | `glm4-moe-lite.md` |
| Kimi-K2 | `kimi-k2.md` |
| gpt-oss (MXFP4 experts, attention sinks, interleaved gate/up) | `gpt-oss.md` |
| Llama 4 (config from a mirror: UNVERIFIED) | `llama4.md` |
| MiniMax | `minimax-m2.md` |
| Mamba hybrids | `nemotron-h.md`, `granite-hybrid.md`, `jamba.md` |
| Mistral / Mixtral | `mistral4.md` |
| Gemma 4 MoE | `gemma4-moe.md` |
| SSMs, Gated DeltaNet/KDA, sparse-attention indexers, hashed n-gram tables, hyper-connections | `alternatives.md` |

## Rules
- Router semantics differ by family (softmax vs sigmoid vs sqrt-softplus; bias for selection
  only vs in the weights; renormalise or not; scaling factor). Check the card's router section
  before transferring any result about pruning, active-k or calibration.
- Removing experts: slice every per-expert tensor the card lists (router rows, selection bias,
  expert weights) and re-check index remapping. In transformers 5 the sentinel index is masked
  only under expert parallelism; elsewhere disable a slot with a duplicate top-1 index and weight 0.
- Numbers you derive from a card are INFERRED unless the card states them as checked.
- DeepSeek-V4.1 is in the `deepseek-v41` skill, not here.
