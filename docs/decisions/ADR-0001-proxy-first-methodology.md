# ADR-0001: Proxy-first, CPU-first experimentation

**Status:** accepted (2026-12-16)

## Context
The flagship (DeepSeek-V4.1-Flash-1214) is 475 GiB, so forward passes need multi-GPU
hardware or a 256+ GB unified-memory machine. Neither is confirmed available. The working
container is CPU-only, with 4 cores and 15 GB RAM.

## Decision
Develop and validate tooling and protocols on smaller open MoE models from the same router
family:
- **CPU proxy:** `ai-sage/GigaChat3.1-10B-A1.8B-bf16`, deepseek_v3 architecture, MIT. Run through
  a layer-streamed executor, because the bf16 weights (23 GB) exceed RAM.
- **First GPU proxy:** a 15–35B MoE that fits one 24–80 GB GPU.
- **Flagship:** only for experiments whose proxy results justify the cost.

## Consequences
- Cheap, reproducible iteration.
- Proxy results are labelled as such and must be re-tested on the flagship before any claim
  about it.
- Tooling must use the stock `transformers` MoE interfaces, so the same code runs on every HF
  MoE family.
