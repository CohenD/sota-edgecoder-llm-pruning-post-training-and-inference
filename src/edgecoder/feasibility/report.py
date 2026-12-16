"""Generate a markdown feasibility report (analytical estimates, never measurements).

    python -m edgecoder.feasibility.report --hardware mac_studio_m5_ultra_256gb --out report.md
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path

from edgecoder.feasibility.perf import GiB, SpecDecode, decode_step, memory_plan, prefill_time_s
from edgecoder.feasibility.specs import load_hardware, load_model

CTX = [16_384, 131_072, 524_288, 1_048_576]


def _t(rows: list[list], header: list[str]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def build(model_name: str, hw_name: str, extra_hw: list[str]) -> str:
    m, profs = load_model(model_name)
    hw = load_hardware(hw_name)
    native = profs["native"]
    s = [f"# Feasibility report: {m.name} on {hw.name}",
         "",
         "> **Analytical estimates from `edgecoder.feasibility`, not measurements.** Efficiency terms are "
         "calibrated on third-party reports (see configs/hardware); FLOPs and SSD IOPS are assumptions.",
         "",
         f"Model revision `{m.revision}`. Hardware: {hw.mem_bw_gbps:.0f} GB/s peak x {hw.bw_efficiency} efficiency, "
         f"{hw.usable_memory_gb} GB usable, {hw.step_overhead_ms} ms/step overhead.", ""]

    # 1. per-token byte decomposition
    s += ["## 1. Bytes read per decoded token (batch 1, no speculation, 16K context)", ""]
    rows = []
    for pn, p in profs.items():
        r = decode_step(m, hw, p, context=16_384)
        tot = r.bytes_dense + r.bytes_experts + r.bytes_kv
        rows.append([pn, f"{r.bytes_dense / 1e9:.2f}", f"{r.bytes_experts / 1e9:.2f}", f"{r.bytes_kv / 1e6:.0f}",
                     f"{100 * r.bytes_dense / tot:.0f}%", f"{r.tok_s_per_seq:.0f}"])
    s += [_t(rows, ["precision profile", "dense GB", "routed GB (top-6)", "KV MB", "dense share", "tok/s"]), ""]

    # 2. memory configurations
    s += ["## 2. Memory plans (500K context, 1 sequence, Engram on SSD unless noted)", ""]
    rows = []
    configs = [("native, all 384 experts, Engram in RAM", native, None, None),
               ("native, all 384 experts", native, None, 0),
               ("native, 288/layer resident (75%)", native, 288, 0),
               ("native, 240/layer resident (62.5%)", native, 240, 0),
               ("mixed ~3-bit experts, all resident", profs["mixed_3bit_experts"], None, 0),
               ("native experts + 4.5b dense, 288/layer", profs["native_experts_q4_dense"], 288, 0)]
    for label, p, res, eng in configs:
        mp = memory_plan(m, hw, p, resident_per_layer=res, engram_ram_gb=eng, context=524_288)
        rows.append([label, f"{mp['total_gib']:.1f}", f"{mp['parts_gib']['routed_experts']:.1f}",
                     "yes" if mp["fits"] else "**no**", mp["max_resident_experts_per_layer"]])
    s += [_t(rows, ["configuration", "total GiB", "experts GiB", f"fits {hw.usable_memory_gb} GB", "max experts/layer"]),
          "", f"KV cache at native storage: {m.attention.kv_bytes_per_token():.0f} B/token "
          f"({524_288 * m.attention.kv_bytes_per_token() / GiB:.2f} GiB at 512K); bf16 storage: "
          f"{m.attention.kv_bytes_per_token('bf16'):.0f} B/token.", ""]

    # 3. single-agent decode grid
    s += ["## 3. Single-agent decode (tok/s) vs context", "",
          "alpha = DSpark per-token acceptance (geometric); rho = expert locality between consecutive tokens "
          "(0 = independent routing, the pessimistic case).", ""]
    p3 = profs["mixed_3bit_experts"]
    rows = []
    scen = [("native, k6", native, 6, None, 0.0), ("native, k4", native, 4, None, 0.0),
            ("native, k3", native, 3, None, 0.0),
            ("native, k6, DSpark a=.8 rho=0", native, 6, SpecDecode(5, alpha=0.8), 0.0),
            ("native, k6, DSpark a=.8 rho=.3", native, 6, SpecDecode(5, alpha=0.8), 0.3),
            ("native, k3, DSpark a=.8 rho=.3", native, 3, SpecDecode(5, alpha=0.8), 0.3),
            ("q4 dense, k6, DSpark a=.8 rho=.3", profs["native_experts_q4_dense"], 6, SpecDecode(5, alpha=0.8), 0.3),
            ("q4 dense, k3, DSpark a=.85 rho=.4", profs["native_experts_q4_dense"], 3, SpecDecode(5, alpha=0.85), 0.4),
            ("3b experts, k6, DSpark a=.8 rho=.3", p3, 6, SpecDecode(5, alpha=0.8), 0.3),
            ("3b experts, k3, DSpark a=.85 rho=.4", p3, 3, SpecDecode(5, alpha=0.85), 0.4),
            ("2.3b experts, k3, DSpark a=.85 rho=.4", profs["aggressive_2bit_experts"], 3, SpecDecode(5, alpha=0.85), 0.4)]
    for label, p, k, sp, rho in scen:
        rows.append([label] + [f"{decode_step(m, hw, p, context=c, top_k=k, spec=sp, locality=rho).tok_s_per_seq:.0f}"
                               for c in CTX])
    s += [_t(rows, ["scenario"] + [f"{c // 1024}K" for c in CTX]), ""]

    # unoptimized indexer sensitivity
    att_naive = dataclasses.replace(m.attention, index_scorers=tuple((r, None) for r, _ in m.attention.index_scorers))
    m_naive = dataclasses.replace(m, attention=att_naive)
    rows = []
    for label, mm, kv in [("idealized indexer, native KV", m, "native"), ("no candidate pre-filter, bf16 KV", m_naive, "bf16")]:
        rows.append([label] + [f"{decode_step(mm, hw, native, context=c, kv_storage=kv).tok_s_per_seq:.0f}" for c in CTX])
    s += ["Sensitivity to the attention implementation (native precision, k6, no speculation):", "",
          _t(rows, ["attention implementation"] + [f"{c // 1024}K" for c in CTX]), ""]

    # 4. aggregate throughput
    s += ["## 4. Aggregate decode across concurrent agents (DSpark a=.8, rho=.3, mixed ~3-bit experts)", ""]
    rows = []
    for n in (1, 2, 4, 8, 16, 32):
        row = [n]
        for c in (65_536, 131_072, 262_144, 524_288):
            mp = memory_plan(m, hw, p3, engram_ram_gb=0, n_seqs=n, context=c)
            r = decode_step(m, hw, p3, n_seqs=n, context=c, spec=SpecDecode(5, alpha=0.8), locality=0.3)
            row.append(f"{r.tok_s_aggregate:.0f} ({r.tok_s_per_seq:.0f}/agent)" + ("" if mp["fits"] else " OOM"))
        rows.append(row)
    s += [_t(rows, ["agents", "64K each", "128K each", "256K each", "512K each"]), ""]

    # 5. SSD offload penalty
    s += ["## 5. On-demand SSD expert offload (native, k6, no speculation, 16K)", ""]
    rows = []
    for res in (384, 360, 336, 288, 240):
        for zs in (0.0, 1.0):
            r = decode_step(m, hw, native, resident_per_layer=res, miss_policy="ssd", zipf_s=zs)
            rows.append([res, zs, f"{100 * r.coverage:.1f}%", f"{r.t_ssd_ms:.1f}", f"{r.tok_s_per_seq:.1f}"])
    s += [_t(rows, ["resident/layer", "zipf s", "routing mass resident", "SSD ms/token", "tok/s"]), ""]

    # 6. prefill
    s += ["## 6. Cold prefill (no prefix cache)", ""]
    rows = []
    for c in CTX:
        r = prefill_time_s(m, hw, p3, c, engram_on_ssd=True)
        rows.append([f"{c // 1024}K", f"{r['t_total_s']:.0f}", f"{r['tok_s']:.0f}", f"{100 * r['attn_flops_fraction']:.0f}%",
                     f"{r['t_engram_io_s']:.0f}"])
    s += [_t(rows, ["context", "seconds", "tok/s", "attention share of FLOPs", "Engram SSD I/O s (overlappable)"]), ""]

    # 7. other hardware tiers
    if extra_hw:
        s += ["## 7. Other hardware tiers (what fits; native precision unless noted)", ""]
        rows = []
        for hn in extra_hw:
            h = load_hardware(hn)
            for pn in ("native", "mixed_3bit_experts", "aggressive_2bit_experts"):
                mp = memory_plan(m, h, profs[pn], engram_ram_gb=0, context=131_072)
                k = mp["max_resident_experts_per_layer"]
                if k / m.n_routed < 0.25:  # too few experts for the estimate to mean anything
                    rows.append([h.name, pn, k, f"{100 * k / m.n_routed:.0f}%", "n/a (<25% resident)"])
                    continue
                tok = decode_step(m, h, profs[pn], resident_per_layer=k, context=131_072).tok_s_per_seq
                rows.append([h.name, pn, k, f"{100 * k / m.n_routed:.0f}%", f"{tok:.0f}"])
        s += [_t(rows, ["hardware", "precision", "max resident experts/layer", "of 384", "tok/s (skip non-resident)"]),
              "", "Non-resident experts are *skipped* (lossy) in the tok/s column; quality impact is unmeasured.", ""]
    return "\n".join(s)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="deepseek_v41_flash_1214")
    ap.add_argument("--hardware", default="mac_studio_m5_ultra_256gb")
    ap.add_argument("--extra-hardware", nargs="*", default=["macbook_pro_m5_max_128gb", "rtx_5090_32gb",
                                                             "macbook_pro_m2_max_32gb"])
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    text = build(a.model, a.hardware, a.extra_hardware)
    if a.out:
        Path(a.out).write_text(text + "\n")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
