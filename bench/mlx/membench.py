"""MLX memory-bandwidth microbenchmarks for MoE-style decoding on Apple silicon.

Subcommands (each prints a table and appends JSON lines to --out):
  env      environment: chip, macOS, MLX version, device info, wired limit
  check    numerical self-check of every MLX call used below (run this first)
  read     raw read roofline: reduction over a large packed buffer (no dequantization)
  dense    (a) chained matmul over a weight set at bf16 / affine 8,4,3,2-bit / mixed / mxfp4, M = 1
  gather   (b) gathered-expert matmul: k of N experts per token, SwiGLU-shaped, over several layers
  dequant  (c) dequantization overhead: read roofline vs quantized_matmul vs bf16 vs dequantize+matmul
  verify   (d) speculative-verify-shaped batches, M = 1..8 tokens, dense and gathered
  all      env + check + read + dense + gather + dequant + verify

Every row reports seconds per pass, realised GB/s (bytes actually stored for the weights read in one pass)
and a tokens/s equivalent = tokens processed per pass / seconds per pass, i.e. the decode rate of a model
whose per-step weight reads equal this weight set. Times are min over interleaved rounds (median and CV also
recorded). Nothing here is model-specific: shapes are command-line parameters.

Example:  python membench.py all --gb 2 --out results.jsonl
CPU smoke test (no GPU numbers):  python membench.py all --smoke --cpu
"""

from __future__ import annotations

import argparse
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import (
    GB,
    QW,
    bench_interleaved,
    dequantize,
    die,
    emit,
    env_info,
    gather_matmul,
    matmul,
    mx,
    quantize,
    routing,
    supports_mxfp4,
    sync,
)

FORMATS = {  # name -> (fmt, bits, group)
    "bf16": ("bf16", 16, 0),
    "q8": ("affine", 8, 64),
    "q4": ("affine", 4, 64),
    "q3": ("affine", 3, 64),
    "q2": ("affine", 2, 64),
    "q4g128": ("affine", 4, 128),
    "mxfp4": ("mxfp4", 4, 32),
}


# ---- weight sets ----------------------------------------------------------------------------------

def make_dense_set(fmt_name: str, d: int, n_mats: int, seed: int = 0) -> list[QW]:
    """n_mats square [d, d] weights; 'mixed' cycles 4/3/2-bit (a stand-in for mixed-precision builds)."""
    mx.random.seed(seed)
    out = []
    for i in range(n_mats):
        w = (mx.random.normal((d, d)) * (1.0 / math.sqrt(d))).astype(mx.bfloat16)
        name = ("q4", "q3", "q2", "q3")[i % 4] if fmt_name == "mixed" else fmt_name
        fmt, bits, g = FORMATS[name]
        q = quantize(w, fmt, bits, g)
        mx.eval(*q.arrays())
        out.append(q)
        del w
    return out


def make_expert_layers(fmt_name: str, n_layers: int, n_experts: int, d: int, dff: int, seed: int = 0):
    """Per layer: up [N, 2*dff, d] (gate and up fused) and down [N, d, dff]."""
    mx.random.seed(seed)
    fmt, bits, g = FORMATS[fmt_name]
    layers = []
    for _ in range(n_layers):
        up = (mx.random.normal((n_experts, 2 * dff, d)) * (1.0 / math.sqrt(d))).astype(mx.bfloat16)
        dn = (mx.random.normal((n_experts, d, dff)) * (1.0 / math.sqrt(dff))).astype(mx.bfloat16)
        qu, qd = quantize(up, fmt, bits, g), quantize(dn, fmt, bits, g)
        mx.eval(*qu.arrays(), *qd.arrays())
        layers.append((qu, qd))
        del up, dn
    return layers


def set_bytes(ws: list[QW]) -> int:
    return sum(q.nbytes for q in ws)


def _norm(y):
    return y * mx.rsqrt(mx.mean(y.astype(mx.float32) * y.astype(mx.float32), axis=-1, keepdims=True) + 1e-6).astype(y.dtype)


def dense_pass(ws: list[QW], x):
    y = x
    for q in ws:
        y = _norm(matmul(y, q))
    return y


def expert_pass(layers, x, idx_per_layer, gates, sort: bool):
    """x [M, d]; idx_per_layer[l] [M, k] uint32; gates [M, k]."""
    y = x
    for (qu, qd), idx in zip(layers, idx_per_layer, strict=True):
        xe = mx.expand_dims(y, (-2, -3))  # [M, 1, 1, d]
        h = gather_matmul(xe, qu, idx, sort)  # [M, k, 1, 2*dff]
        a, b = mx.split(h, 2, axis=-1)
        h = (a * mx.sigmoid(a)) * b
        o = gather_matmul(h, qd, idx, sort)  # [M, k, 1, d]
        o = mx.squeeze(o, -2)
        y = _norm(y + (o * gates[..., None]).sum(axis=-2))
    return y


# ---- reporting ------------------------------------------------------------------------------------

def row(bench: str, variant: str, t: dict, nbytes: float, tokens: int, extra: dict | None = None) -> dict:
    s = t["min_s"]
    return {"bench": bench, "variant": variant, "s_per_pass": s, "median_s": t["median_s"], "cv": t["cv"],
            "GB_read": nbytes / GB, "GBps": nbytes / s / GB, "tokens_per_pass": tokens,
            "tok_s_equiv": tokens / s, **(extra or {})}


def show(r: dict):
    ex = {k: v for k, v in r.items() if k not in ("bench", "variant", "s_per_pass", "median_s", "cv", "GB_read",
                                                    "GBps", "tokens_per_pass", "tok_s_equiv")}
    exs = " ".join(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}" for k, v in ex.items())
    print(f"{r['bench']:8s} {r['variant']:28s} {r['s_per_pass'] * 1e3:9.3f} ms  {r['GBps']:8.1f} GB/s  "
          f"{r['tok_s_equiv']:9.1f} tok/s-eq  read {r['GB_read']:.3f} GB  cv {r['cv']:.3f}  {exs}")


# ---- subcommands ----------------------------------------------------------------------------------

def cmd_env(a, fh):
    info = env_info()
    info["mxfp4_supported"] = supports_mxfp4()
    for k, v in info.items():
        print(f"{k:22s} {v}")
    emit({"bench": "env", **info}, fh)


def _relerr(a, b) -> float:
    a, b = a.astype(mx.float32), b.astype(mx.float32)
    return float(mx.sqrt(mx.sum((a - b) ** 2)) / (mx.sqrt(mx.sum(b**2)) + 1e-12))


def cmd_check(a, fh):
    """Each fast path vs dequantize-then-matmul in float32 on small shapes. Thresholds: the fast kernels
    accumulate in a different order, so they differ from the dequantized reference by ~1e-3 relative error;
    a wrong layout or argument gives O(1). 2e-2 separates the two with a wide margin."""
    mx.random.seed(1)
    ok = True
    d, dff, N, k, M = 256, 128, 16, 4, 3
    x = mx.random.normal((M, d)).astype(mx.bfloat16)
    fmts = ["bf16", "q8", "q4", "q3", "q2"] + (["mxfp4"] if supports_mxfp4() else [])
    for name in fmts:
        fmt, bits, g = FORMATS[name]
        w = (mx.random.normal((dff, d)) / math.sqrt(d)).astype(mx.bfloat16)
        q = quantize(w, fmt, bits, g)
        ref = x.astype(mx.float32) @ dequantize(q).astype(mx.float32).T
        e = _relerr(matmul(x, q), ref)
        qerr = _relerr(dequantize(q), w)  # must be > 0 for a quantized format, else nothing was quantized
        good = e < 2e-2 and (name == "bf16" or qerr > 1e-3)
        ok &= good
        print(f"check matmul  {name:6s} relerr {e:.2e} quant err {qerr:.2e} {'ok' if good else 'FAIL'}")
        emit({"bench": "check", "op": "matmul", "fmt": name, "relerr": e, "quant_relerr": qerr, "ok": good}, fh)
        we = (mx.random.normal((N, dff, d)) / math.sqrt(d)).astype(mx.bfloat16)
        qe = quantize(we, fmt, bits, g)
        idx = mx.array(routing(M, N, k, 0.0, random.Random(0)), dtype=mx.uint32)
        out = gather_matmul(mx.expand_dims(x, (-2, -3)), qe, idx)  # [M, k, 1, dff]
        wd = dequantize(qe).astype(mx.float32)  # [N, dff, d]
        ref = mx.stack([mx.stack([x[i].astype(mx.float32) @ wd[int(idx[i, j].item())].T for j in range(k)])
                        for i in range(M)])
        e = _relerr(mx.squeeze(out, -2), ref)
        good = e < 2e-2 and tuple(out.shape) == (M, k, 1, dff)
        ok &= good
        print(f"check gather  {name:6s} relerr {e:.2e} shape {tuple(out.shape)} {'ok' if good else 'FAIL'}")
        emit({"bench": "check", "op": "gather", "fmt": name, "relerr": e, "shape": list(out.shape), "ok": good}, fh)
    print("CHECK", "PASSED" if ok else "FAILED")
    if not ok:
        die("self-check failed: do not trust the timings; please report the output above")


def _n_mats(gb_bf16: float, d: int) -> int:
    return max(2, int(gb_bf16 * GB / (d * d * 2)))


def cmd_read(a, fh):
    """Read roofline: sum over a uint32 buffer of --gb GB, split in chunks (one reduction per chunk)."""
    n_chunks = 16
    per = int(a.gb * GB / 4 / n_chunks)
    bufs = [mx.random.randint(0, 1 << 30, (per,), dtype=mx.uint32) for _ in range(n_chunks)]
    mx.eval(*bufs)
    t = bench_interleaved({"read": lambda bufs=bufs: [mx.sum(b) for b in bufs]}, iters=a.iters, rounds=a.rounds)
    r = row("read", f"uint32 sum {a.gb:g}GB", t["read"], sum(b.nbytes for b in bufs), 1,
            {"note": "reduction roofline"})
    show(r)
    emit(r, fh)
    del bufs


def cmd_dense(a, fh):
    n = _n_mats(a.gb, a.d)
    fmts = [f for f in a.formats.split(",") if f != "mxfp4" or supports_mxfp4()]
    sets = {f: make_dense_set(f, a.d, n) for f in fmts}
    xs = {M: mx.random.normal((M, a.d)).astype(mx.bfloat16) for M in (1,)}
    fns = {f: (lambda ws=ws, xs=xs: dense_pass(ws, xs[1])) for f, ws in sets.items()}
    t = bench_interleaved(fns, iters=a.iters, rounds=a.rounds)
    for f, ws in sets.items():
        b = set_bytes(ws)
        r = row("dense", f"{f} {n}x[{a.d}x{a.d}] M=1", t[f], b, 1,
                {"bits_per_weight": 8 * b / (n * a.d * a.d), "n_mats": n})
        show(r)
        emit(r, fh)
    return sets


def _expert_cfg(a, fmt):
    layers = make_expert_layers(fmt, a.layers, a.experts, a.expert_d, a.dff)
    per_expert = (layers[0][0].nbytes + layers[0][1].nbytes) / a.experts
    return layers, per_expert


def _routes(a, M, seed):
    rng = random.Random(seed)
    idx, uni = [], []
    for _ in range(a.layers):
        r = routing(M, a.experts, a.topk, a.overlap, rng)
        idx.append(mx.array(r, dtype=mx.uint32))
        uni.append(len({e for t in r for e in t}))
    gates = mx.full((M, a.topk), 1.0 / a.topk, dtype=mx.bfloat16)
    return idx, uni, gates


def cmd_gather(a, fh, Ms=(1,)):
    fmts = [f for f in a.expert_formats.split(",") if f != "mxfp4" or supports_mxfp4()]
    for fmt in fmts:
        layers, per_expert = _expert_cfg(a, fmt)
        fns, meta = {}, {}
        for M in Ms:
            idx, uni, gates = _routes(a, M, seed=M)
            x = mx.random.normal((M, a.expert_d)).astype(mx.bfloat16)
            fns[M] = (lambda x=x, idx=idx, gates=gates, layers=layers: expert_pass(layers, x, idx, gates, a.sort))
            meta[M] = uni
        t = bench_interleaved(fns, iters=a.iters, rounds=a.rounds)
        for M in Ms:
            union_bytes = sum(meta[M]) * per_expert
            r = row("gather" if len(Ms) == 1 else "verifyE", f"{fmt} {a.layers}L k{a.topk}/{a.experts} M={M}", t[M],
                    union_bytes, M, {"union_per_layer": sum(meta[M]) / a.layers,
                                     "naive_GB_if_no_reuse": M * a.topk * a.layers * per_expert / GB,
                                     "expert_MB": per_expert / 1e6, "overlap": a.overlap,
                                     "kappa_vs_M1": t[M]["min_s"] / t[Ms[0]]["min_s"]})
            show(r)
            emit(r, fh)
        del layers


def cmd_dequant(a, fh):
    """Same logical weights: packed read roofline vs quantized_matmul vs bf16 matmul vs dequantize+matmul."""
    n = _n_mats(a.gb, a.d)
    for name in a.formats.split(","):
        if name in ("bf16", "mixed") or (name == "mxfp4" and not supports_mxfp4()):
            continue
        ws = make_dense_set(name, a.d, n)
        x = mx.random.normal((1, a.d)).astype(mx.bfloat16)

        def read_only(ws=ws):
            return [mx.sum(q.w) for q in ws]  # packed codes only; integer reduction, no dequantization

        def deq_then_mm(ws=ws, x=x):
            y = x
            for q in ws:
                y = _norm(y @ dequantize(q).T)
            return y

        fns = {"read": read_only, "qmm": (lambda ws=ws, x=x: dense_pass(ws, x)), "deq+mm": deq_then_mm}
        t = bench_interleaved(fns, iters=a.iters, rounds=a.rounds)
        b = set_bytes(ws)
        bw = sum(int(q.w.nbytes) for q in ws)
        bf = n * a.d * a.d * 2
        read_gbps = bw / t["read"]["min_s"]
        for v, nb in (("read", bw), ("qmm", b), ("deq+mm", b + 2 * bf)):
            r = row("dequant", f"{name} {v}", t[v], nb, 1,
                    {"GBps_over_read_roofline": nb / t[v]["min_s"] / read_gbps,
                     "time_over_ideal_read_of_same_bytes": t[v]["min_s"] / (b / read_gbps)})
            show(r)
            emit(r, fh)
        del ws
    bfws = make_dense_set("bf16", a.d, n)
    x = mx.random.normal((1, a.d)).astype(mx.bfloat16)
    t = bench_interleaved({"bf16": lambda: dense_pass(bfws, x)}, iters=a.iters, rounds=a.rounds)
    r = row("dequant", "bf16 mm (reference)", t["bf16"], set_bytes(bfws), 1)
    show(r)
    emit(r, fh)


def cmd_verify(a, fh):
    Ms = tuple(int(m) for m in a.batch.split(","))
    n = _n_mats(a.gb, a.d)
    for f in a.verify_formats.split(","):
        if f == "mxfp4" and not supports_mxfp4():
            continue
        ws = make_dense_set(f, a.d, n)
        xs = {M: mx.random.normal((M, a.d)).astype(mx.bfloat16) for M in Ms}
        t = bench_interleaved({M: (lambda M=M, ws=ws, xs=xs: dense_pass(ws, xs[M])) for M in Ms}, iters=a.iters, rounds=a.rounds)
        b = set_bytes(ws)
        for M in Ms:
            r = row("verifyD", f"{f} {n}x[{a.d}x{a.d}] M={M}", t[M], b, M,
                    {"kappa_vs_M1": t[M]["min_s"] / t[Ms[0]]["min_s"]})
            show(r)
            emit(r, fh)
        del ws
    old = a.expert_formats
    a.expert_formats = a.verify_formats.split(",")[0] if a.verify_formats else old
    cmd_gather(a, fh, Ms=Ms)
    a.expert_formats = old


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["env", "check", "read", "dense", "gather", "dequant", "verify", "all"])
    p.add_argument("--gb", type=float, default=2.0, help="bf16-equivalent size of the dense weight set (GB)")
    p.add_argument("--d", type=int, default=4096, help="dense matrix dimension")
    p.add_argument("--formats", default="bf16,q8,q4,q3,q2,mixed,mxfp4")
    p.add_argument("--verify-formats", default="q4,bf16")
    p.add_argument("--expert-formats", default="q4,q2,mxfp4")
    p.add_argument("--experts", type=int, default=128, help="experts per layer (N)")
    p.add_argument("--topk", type=int, default=8, help="experts per token (k)")
    p.add_argument("--layers", type=int, default=8, help="MoE layers in the gathered benchmark")
    p.add_argument("--expert-d", type=int, default=2048, help="hidden size feeding the experts")
    p.add_argument("--dff", type=int, default=768, help="expert intermediate size")
    p.add_argument("--overlap", type=float, default=0.0, help="prob. a token reuses the previous token's expert")
    p.add_argument("--sort", action="store_true", help="pass sorted_indices=True to the gathered kernels")
    p.add_argument("--batch", default="1,2,3,4,6,8", help="tokens per verify pass")
    p.add_argument("--iters", type=int, default=10)
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--cpu", action="store_true", help="run on the CPU device (smoke test only)")
    p.add_argument("--smoke", action="store_true", help="tiny shapes; checks the plumbing, not performance")
    p.add_argument("--out", default="membench_results.jsonl")
    a = p.parse_args(argv)
    if mx is None:
        die("mlx is not installed: pip install -r requirements.txt")
    if a.cpu:
        mx.set_default_device(mx.cpu)
    if a.smoke:
        a.gb, a.d, a.expert_d, a.experts, a.topk, a.layers, a.dff, a.iters, a.rounds = 0.02, 512, 256, 16, 4, 2, 128, 2, 2
    with open(a.out, "a") as fh:
        emit({"bench": "args", **vars(a)}, fh)
        cmds = ["env", "check", "read", "dense", "gather", "dequant", "verify"] if a.cmd == "all" else [a.cmd]
        for c in cmds:
            print(f"\n== {c} ==")
            {"env": cmd_env, "check": cmd_check, "read": cmd_read, "dense": cmd_dense, "gather": cmd_gather,
             "dequant": cmd_dequant, "verify": cmd_verify}[c](a, fh)
            sync()
            if hasattr(mx, "clear_cache"):
                mx.clear_cache()
    print(f"\nresults appended to {a.out}")


if __name__ == "__main__":
    main()
