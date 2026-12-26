---
name: tilegym-monkey-patch-kernels-to-transformers
description: Integrate TileGym kernels into Hugging Face `transformers` models by replacing the library's
  submodule(s) and certain class(es)' implementations, and patching certain class(es)' init/forward/load
  weight methods prior to instantiating models. Used when the user requires integrating TileGym kernels
  into `transformers` models.
license: CC-BY-4.0 AND Apache-2.0
metadata:
  author: TileGym Team <TileGym@nvidia.com>
  version: 2026.06.03
  tags:
  - tilegym
  - transformers
  - integration
  - kernel
  - monkey-patch
  vendored-from: https://github.com/NVIDIA/skills@350d0d11e6e87450b81bfb2f5c970671516ab620
  vendored-path: skills/tilegym-monkey-patch-kernels-to-transformers
  vendored-review: '2026-12-16'
  local-patches: md-only copy; autonomous auto-kernelize loop (unattended git commit/reset) removed; allowed-tools
    removed
---
# Integrate and create cuTile kernels into 🤗 Transformers
The main purpose of TileGym project is to provide performant kernels for LLM training and inference. We will integrate proper kernels available in TileGym project to LLM models provided by Hugging Face `transformers` library to validate end-to-end functional correctness and performance improvements. Instead of modifying `transformers` source code, we will take a non-intrusive monkey-patch approach: We will replace certain modules/classes/methods in `transformers` library that implement the Transformer model we would like to integrate, such that at model instantiation, that model's core components will be replaced by TileGym implementations. At runtime the model will actually invoke TileGym kernels under the hood. In addition, we will follow an auto-research-style agent harness loop to create and integrate new cuTile kernels to the target model to improve kernel coverage and end-to-end throughput.

## Instructions
This is for human readers: Simply prompt your favorite AI Agent with skill name and target model ID. E.g.,:
```Claude/CodeX
Hi, please /monkey-patch-kernels-to-transformers Qwen/Qwen3.5-0.8B.
```
The Agent might ask you several questions. Make clarifications and give a go confirmation.

## Workflow
1. Prepare experiment environment. Follow [environment-setup.md](./references/environment-setup.md)
2. Integrate existing TileGym kernels to the target model. Follow [kernel-integration.md](./references/kernel-integration.md)
3. (Not vendored here: the upstream autonomous auto-kernelize loop, which commits and resets git without asking.) Propose new cuTile kernels for uncovered code to the user instead.
   * Feel free to add new cuTile kernels with constraints in mind
   * Stop and report after kernel integration; ask before creating new kernels
4. Summarize and report

## Disciplines
This is for AI Agents executing this workflow.

### Kernel inventory
Reusable transformer-local kernels must be represented with FlashInfer-Bench-style Definition and Solution metadata. Follow [kernel-inventory-schema.md](./references/kernel-inventory-schema.md) when researching compute requirements, inventorying existing kernels, proposing candidates, or creating new generated kernels.

## Local notes (added when vendored into this repo)

- Agents commit only when the user asks (references/kernel-integration.md tells the agent to commit). GPU access and Docker builds follow this repo's compute rules.
- CC-BY-4.0 attribution: content by NVIDIA (https://github.com/NVIDIA/skills), licensed CC-BY-4.0 / Apache-2.0. Changes made: Markdown-only copy, `allowed-tools` removed, `evals/` fixtures dropped, local notes added.
