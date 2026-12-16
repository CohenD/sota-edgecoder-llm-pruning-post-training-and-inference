# Prior-art matrix (published work)

Verified on 2026-12-16 against primary sources (arXiv abstract pages, model cards, repositories) by
the literature-review workflow (`.claude/skills/literature-review`). It lists **published** work
only. Re-verify any entry before citing it in a publication: ids after mid-2026 were checked by
hand, and some reported numbers come from third-party cards.

## Leads supplied at project start: corrections

- **Base model of leads 1 and 2.** ISTA Coder and twig are built on **DeepSeek-V4.1-Flash-1017**, not 1214. The two configs match exactly, but the weights differ.
- **ISTA "1 bit".** It is an effective rate: 72.12 GB over the *original* 551.9B transformer params. Kept params average 2.06 bits, and the whole model including Engram is 1.92 bpw.
- **ISTA disclosure.** Calibration data and eval harness are undisclosed; there are no CIs and the card still has TBDs. The SWE-bench Verified figures (77.00 vs 81.20) are ISTA's own, at reasoning effort 50.
- **twig is not offloading.** All 15,360 experts are resident; hot vs cold is a *precision* split (MXFP4 vs IQ2/IQ3).
- **EcoSpec's 1.62×** is versus autoregressive decoding on Qwen3-235B. On DeepSeek-V3.1 the gain over MTP SD is 1.10→1.15×.
- **OMP-MoE's 93.3%** is on 6 likelihood tasks, not code; its 1.55× combines static pruning with adaptive routing; no code is released.
- **DSpark production numbers** (60–85% faster per user, +51% throughput) are on DeepSeek-**V4**. The V4.1 tech report gives no DSpark acceptance or speedup.
- **Engram's under-3% overhead** is host **DRAM** on dense 4B/8B backbones; SSD was proposed, not measured. SSD numbers on V4.1 come from SlackTier (at most 1.4% TPOT on 4 NVMe) and community cards.
- **Lead 3 title.** "Half the Experts, All the Code" is not the arXiv title; the paper is 2607.16721, "One-Shot Domain Pruning of Mixture-of-Experts LLMs for Coding". It has no DeepSeek experiments.
- **DSpark head structure.** The draft head is itself MoE (128 experts, top-3), and the model is multimodal; the user's description omitted both.

## Most relevant work

Ordered by relevance to the project; DeepSeek-V3/V4 and Qwen3-MoE results are flagged.

| # | arXiv | Work | One-line finding (as verified) |
|---|---|---|---|
| 1 | 2609.18916 | HOPE (Tseng et al., Amazon; awslabs/HOPE, Apache-2.0) | Second-order expert pruning. On Qwen3.5-35B-A3B at 50% (SWE-Bench Pro, base 50.16), **calibrating on 500 self-generated SWE-bench Verified trajectories instead of Evol-CodeAlpaca** lifts HOPE from 43.84 to 50.63 and REAP from 39.61 to 46.78. Cross-calibration keep-set Jaccard is about 0.60. Includes a 1B-token SFT recovery. The HF blog (2026-11-09) reports different numbers (HOPE 42.3, unpruned 41.8, REAP 36.2) with no calibration set stated: inconsistent with the paper. |
| 2 | 2510.13999 | REAP (CerebrasResearch/reap, Apache-2.0) | Router-weighted activation pruning. Qwen3-Coder-480B at 50% scores SWE-bench Verified 0.522 vs 0.540; Kimi-K2 at 50% scores 0.576 vs 0.554. Models of 110B and up are calibrated on xlam plus SWE-smith trajectories mixed together, with no ablation of the trajectory data. |
| 3 | 2609.25809 | You Only Need 2/3 (lead 4) | Uniform ⌈2K/3⌉ keeps 98.8%. **DeepSeek-V4-Flash K=6→4 keeps 98.5%, K=3 keeps 96.5%.** Dynamic rules barely beat uniform truncation. |
| 4 | 2608.24938 | ExFold | **DeepSeek-V4-Flash on H800:** direct K=3 retains 88.17%; folding variants P3+D64 retain 97.68% and P3+D128 99.32%. |
| 5 | 2609.04575 | Training-Free Halving of Activated Experts | Activate the top k1 experts but normalize by the top-k2 mass. Qwen3.6-35B-A3B 8→4 costs 0.35 MMLU vs 4.65 for naive truncation; Qwen3.5-397B 10→5 costs 0.55. |
| 6 | 2611.06147 | SafeStart | Reducing active experts raises jailbreak compliance by 6.6–18.4 pp. Fix: run full experts for the prompt and first 8 tokens, then reduced (fused vLLM kernel). Keeping about 2/3 gives 15–28% faster decode (RTX A6000, batch 8). |
| 7 | 2510.19366 | MoE-Prism | Per-request top-k in **one vLLM instance**, via sub-expert refactoring (OLMoE, Qwen3-30B-A3B, DeepSeek-V2-Lite). States that no prior serving system exposes externally specified per-request top-k. |
| 8 | 2610.28369 | Don't Skip the Baseline | Controlled comparison of four dynamic expert-skipping methods; static top-k reduction is hard to beat. |
| 9 | 2504.06792 | EASY-EP | Few-shot domain expert localization on **DeepSeek-R1 / V3-0324**: keeping half the experts gives 2.99× throughput at equal memory. |
| 10 | 2607.16721 | One-Shot Domain Pruning for Coding (lead 3) | Qwen3.6: REAP 50% is free on HE+ and costs −4.5 MBPP+. Pruning beats quantization only below about 3 bits. LoRA plus router healing recovers 52% of the gap. |
| 11 | 2609.31631 | OMP-MoE (lead 5) | Fast mask search (641 s). 93.3% retained at 50% on Qwen3-30B-A3B, likelihood tasks only. No code. |
| 12 | 2607.12696 | EcoSpec (lead 6) | Cost-aware draft trees for MoE. **DeepSeek-V3.1 MTP: only 1.10→1.15× over the SD baseline**; expert union barely changes. |
| 13 | 2602.16052 | MoE-Spec (McDanel et al.) | Lossy verification-time expert budget (truncate or substitute low-ranked experts in the union): +10–30% throughput over EAGLE-3 on OLMoE, Qwen3-30B, Mixtral. |
| 14 | 2608.02989 | AcceptMoE (v2 2026-12-14) | Verifier-side self-sizing expert set weighted by commitment: 1.29× resident, 2.06× offloaded, −0.27 pp. Argues token count, expert-union size and expert-byte traffic are distinct cost measures. |
| 15 | 2612.01990 | RIVET (2026-12-01) | Training-free, lossless MoE self-speculation. The drafter is the target with router-informed per-layer expert budgets; up to 1.55×. |
| 16 | 2610.38981 | Why SD Works Better Than Predicted on Sparse MoE | 10 MoEs (30B–1T, 8–512 experts). Fine-grained models get higher SD speedup at low batch than the "concave" theory predicts. The expert union is 21–34% below the independence assumption. |
| 17 | 2610.34440 | SD for MoE: Expert Bytes, Kernel Bandwidth, Best Draft Length | Step time = requested bytes / effective bandwidth + fixed time. With deduplicating kernels the best draft length is a monotone staircase in the acceptance rate. |
| 18 | 2607.05147 | DSpark (lead 8) | +27–31% acceptance over Eagle3 on Qwen3. Production numbers are on DeepSeek-V4. |
| 19 | 2611.13413 | SlackTier (Huang & Liu, 2026-11-10) | **DeepSeek-V4.1 on SGLang, 4×H200: Engram tables on NVMe** cost at most 1.4% TPOT across 4 NVMe drives. SSD-tiered Engram on V4.1 is therefore published (datacenter hardware, not unified memory). |
| 20 | 2607.07388 | TF-Engram | Train-free Engram with GPU–DRAM–SSD tiers, building phrase-specific memory offline. |
| 21 | 2601.07372 | Engram (lead 8) | 100B table in host DRAM costs under 3% (dense 4B/8B, H800). NVMe tier proposed but not measured. |
| 22 | 2603.02217 | Router calibration for retraining-free MoE compression | Post-compression degradation comes largely from router-expert mismatch. Calibrate only the router and keep experts frozen. |
| 23 | 2610.41366 | Replacement operators in training-free expert pruning | With the mask held fixed, the survivors' gate scale is the largest effect. On routers trained *without* top-k renormalization, renormalizing survivors costs 0.8–8.5 points. |
| 24 | 2610.02951 | Dynamic Expert Pruning for Multi-Agent Systems | Per-request pruning masks chosen from the prompt, instead of one static mask, for heterogeneous multi-agent workloads. |
| 25 | 2606.03328 | Capability-coverage calibration | At 60% sparsity, calibration strategies 2.85 apart on commonsense accuracy diverge by 51.9 points in code retention. A balanced four-way mixture works best. |

**Additional verified ids, by topic:**

*Pruning, merging and recovery*
- Super Experts 2507.23279 ("Unveiling Super Experts in MoE LLMs"): a few experts drive massive activations / attention sinks; pruning them collapses the model
- NAEE 2402.14800; MC-SMoE 2310.01334; HC-SMoE 2410.08589; Sub-MoE 2506.23266; REAM 2604.04356
- MAN/MSAN "How to score experts" 2606.15716
- MAESTRO 2607.08601. Its "trajectories" are cross-layer routing Markov chains, **not agentic traces**.
- Martin et al. 2605.28042 (translation specialists: 50% pruned is free; 75% needs short SFT)
- GEAR² 2611.20616 (reconstruct pruned experts from activated ones)
- MoE-I² 2411.01016; SlimQwen 2605.08738; Nemotron Puzzle 2607.04371; Generic TB-Coverage 2607.01710

*Dynamic and runtime top-k*
- Ada-K 2410.10456; top-p routing 2403.07652; LExI 2509.02753
- Elastic MoE 2509.21892 and Matryoshka MoE 2509.26520 (both need training)
- Elbow routing 2608.04401; BASE 2609.36222; 2505.03531

*Speculative decoding for MoE*
- MoESD 2505.19645; Cascade 2506.20675; EVICT 2605.00342
- DraftExpert 2607.24434 (expansion-aware self-spec on device)
- S2-MoE 2608.15018 (code angerybob/S2-MoE); ELMoE-3D 2604.14626
- Expert coactivation 2609.22471; Limits of Speculation 2609.22156
- Specter 2511.14102; Prefetch-Steered Routing 2610.34721; DFlash 2602.06036; Quantize Target/Drafter 2607.04244

*Offloading and caching*
- Mixtral offloading 2312.17238; MoE-Infinity 2401.14361; Fiddler 2402.07033; ProMoE 2410.22134
- HOBBIT 2411.01433 (mixed-precision offload)
- DuoServe 2509.07379; Mira 2609.38090; SeqMoE 2609.12978; Bevy 2611.04794; AdaOffload 2611.10219
- Ferry 2612.14885; PACER 2612.02987 (high-bandwidth flash)
- Reproducible expert-caching evaluation 2608.07911

*Mixed-precision MoE quantization*
- MxMoE 2505.05799; MoPEQ 2509.02512; EAQuant 2506.13329; MoEQuant 2505.03804; MiLo 2504.02658
- DynaExq 2511.15015; QuantMoE-Bench 2406.08155; QMoE 2310.16795; MoQE 2310.02410
- GEMQ 2605.23078; AlphaQ 2606.04980 (calibration-free bit allocation)

*Engram tiers*
- FlexEngram 2611.37738 (CXL tiers); NGM 2605.16893

*Non-arXiv*
- SGLang "Paged Experts" (LMSYS blog, 2026-12-02): DeepSeek-V4-Flash with an NVMe tier runs at 13.0 tok/s with 8 of 256 experts resident on an RTX 5070 Ti; gpt-oss-20b runs about 1.5% slower than fully resident.
- llama.cpp issue #19528 (runtime expert count): closed as not planned. `--override-kv <arch>.expert_used_count=int:N` already works at **load time**.


## DeepSeek-V4.1 primary sources

### Tech report: arXiv 2609.19969 (2026-09-17)

**Architecture:**
- 552B backbone plus 196B Engram.
- CED layout: 20 encoder + 20 decoder layers. Prefill activates 8B params and decode 16B.
- CSA2 with Full, Reindex and Reuse modes, and a Hierarchical Sparse Indexer (2048 blocks × 8).
- Global KV of 890 B/token; persistent KV is 1/8 of V4's.
- Single-Pass mHC (`hc_mult 4`, 20 Sinkhorn iterations).

**Engram:** FP8 tables in the report (the HF checkpoint ships the tables in its own format). Modules sit at layers 1 and 14 and are "prefetched from host memory via background RDMA transfers".
- **The report gives no SSD/NVMe overhead number.**

**DSpark:** 3 blocks, SWA 128, 5 draft positions, a Markov head and a confidence head. It is trained after pre-training with the backbone frozen.
- **The report gives no V4.1 acceptance length or speedup for DSpark.**
- Searched the report text for accept, speedup, tokens per step and τ.

### Engram: arXiv 2601.07372 (Cheng et al., 2026-01-12; ACL 2026)

- **Offload claim:** offloading a **100B table to host DRAM** costs less than 3%.
- **What was measured:** H800 with nano-vLLM on **dense 4B/8B backbones**:
  - 9,031.62 → 8,858.28 tok/s
  - 6,315.52 → 6,140.02 tok/s
  - roughly 2–3% in both cases.
- The paper *proposes* a multi-level cache with an NVMe SSD tier but does **not** measure it.
- The 3% figure is therefore **DRAM, not SSD, and not on DeepSeek-V4.1**.

### DSpark: arXiv 2607.05147 (2026-07-06)

**Accepted length gains:**

| Backbone | vs Eagle3 | vs DFlash |
|---|---|---|
| Qwen3-4B | +30.9% | +16.3% |
| Qwen3-8B | +26.7% | +18.4% |
| Qwen3-14B | +30.0% | +18.3% |

**Qwen3-4B τ by domain:** math 6.11, code 5.70, chat 4.89.

**Production numbers are on DeepSeek-V4, not V4.1:**
- vs MTP-1 at matched throughput: 60–85% faster per-user speed (V4-Flash).
- +51% throughput at an 80 tok/s SLA.

### mHC: arXiv 2512.24880 (Xie et al., 2025-12-31)

Identified; no inference-relevant numbers were needed.

### Community measurements of DSpark on V4.1

These are not official:
- botdevhq on 1017: about 3.0 tok/round offline, block 7.
- botdevhq on 1214 MLX: 0.95–3.27 acc/round depending on task.
- patrickbdevaney on REAP192 1017: 73–81% acceptance with up to 3 drafted per step.
