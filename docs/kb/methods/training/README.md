# Training methods: index

**Scope.** Source-grounded references for post-training and recovery methods: distillation,
parameter-efficient fine-tuning, preference optimisation and RL, and forgetting / capability
preservation. Every statement cites a primary source (arXiv id with section, equation or
algorithm, or repo @ SHA with file:lines). Anything marked INFERRED is reasoning, not a sourced
fact. Public, verified facts only: no project results or plans.

**Sources verified on 2026-12-16.** Pins are listed at the top of each file. Code pins used here:
- huggingface/trl `b292ec4183b13bc8bfc0628df7a3fa5f8486deb2`
- huggingface/peft `bf1ff3a1460d82c3cee9d8999425a19e3a97e620`
- NVlabs/DoRA `7e2f10abbe8efe212c8fca1d983ae1d04ef13a18`
- vllm-project/vllm `2bb0055ea8eb580baa5d77daab5cf565b9c191c7`
- sgl-project/sglang `e7ff651c693ba4dcad6fb39dea157f1bbfaf5886`

| File | Covers |
|---|---|
| [distillation.md](distillation.md) | Hinton KD and the T² rule; forward/reverse KL and generalized JSD (with the TRL β convention); word- and sequence-level KD; GKD and MiniLLM on-policy distillation; FitNets/TinyBERT feature KD; Minitron pruning-plus-distillation and teacher correction |
| [peft.md](peft.md) | LoRA (α/r, init), QLoRA (NF4, double quantization, paged optimizers), DoRA; peft `target_parameters` / `ParamWrapper` for fused 3-D MoE expert tensors and router targeting |
| [preference_and_rl.md](preference_and_rl.md) | PPO and InstructGPT PPO-ptx, DPO, GRPO, DAPO, Dr. GRPO, GSPO, DeepSeek-V3.2 GRPO changes, R1 settings; TRL GRPO defaults; RLVR for code; MoE routing replay (GSPO Routing Replay, R3, V3.2 Keep Routing) |
| [forgetting_and_capability_preservation.md](forgetting_and_capability_preservation.md) | Forgetting metrics; "LoRA learns less and forgets less"; RL's Razor (KL(π0‖π) predicts forgetting); mitigations; recovery fine-tuning after pruning (LLM-Pruner, Sheared LLaMA, Minitron); safety regression from fine-tuning (Qi et al.) |

## Discrepancies between widely used sources and primary sources

Each item is detailed in its file.
- **GKD paper**: its §2 says reverse/forward KL are "mean and mode-seeking". Its own App. A.7
  caption has the mapping the other way round.
- **LoRA init**: the LoRA paper initialises A Gaussian. peft and loralib default to Kaiming
  uniform.
- **DoRA norm**: the DoRA paper writes a per-column norm. The official code and peft use a
  per-output-row norm.
- **TRL defaults**:
  - `GKDTrainer` computes its loss at T = 1 regardless of `temperature`;
  - `DistillationTrainer` defaults to β = 1.0 (reverse KL);
  - GRPO defaults to `loss_type="dapo"`, β = 0 and `use_bias_correction_kl=True`.
- **GRPO variants**: the DeepSeek-V3.2 advantage has no std normalisation. R1 used clip ε = 10.
- **MoE routing replay**: three distinct mechanisms are often conflated.
- **Tülu 3 RLVR** does not cover code.
