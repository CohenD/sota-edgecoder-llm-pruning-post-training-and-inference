"""Shared helpers for the MLX memory-bandwidth microbenchmarks (timing, environment, quantization).

Only depends on `mlx` and the Python standard library. Written against the MLX 0.32.x Python API;
calls whose signature changed across versions are wrapped so a mismatch fails loudly in `check`.
"""

from __future__ import annotations

import json
import platform
import random
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass

try:
    import mlx.core as mx
except ImportError:  # pragma: no cover - reported by the CLI
    mx = None

GB = 1e9


# ---- environment ---------------------------------------------------------------------------------

def _sysctl(name: str) -> str | None:
    try:
        return subprocess.check_output(["sysctl", "-n", name], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def device_info() -> dict:
    for fn in ("device_info",):
        f = getattr(mx, fn, None)
        if f is not None:
            try:
                return dict(f())
            except Exception:
                pass
    try:
        return dict(mx.metal.device_info())
    except Exception:
        return {}


def env_info() -> dict:
    info = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "macos": platform.mac_ver()[0] or None,
        "machine": platform.machine(),
        "chip": _sysctl("machdep.cpu.brand_string"),
        "mem_bytes": _sysctl("hw.memsize"),
        "iogpu_wired_limit_mb": _sysctl("iogpu.wired_limit_mb"),
        "mlx": getattr(mx, "__version__", None) if mx is not None else None,
        "default_device": str(mx.default_device()) if mx is not None else None,
        "metal_available": bool(mx.metal.is_available()) if mx is not None else False,
    }
    if mx is not None:
        di = device_info()
        info["device_info"] = {k: (v if isinstance(v, (int, float, str, bool)) else str(v)) for k, v in di.items()}
    return info


# ---- quantization wrappers -----------------------------------------------------------------------

@dataclass
class QW:
    """A quantized (or plain) weight: w is [..., out, in] (transpose=True convention)."""

    fmt: str  # "bf16" | "affine" | "mxfp4"
    w: object
    scales: object = None
    biases: object = None
    bits: int = 16
    group_size: int = 0

    @property
    def nbytes(self) -> int:
        return sum(int(a.nbytes) for a in (self.w, self.scales, self.biases) if a is not None)

    def arrays(self):
        return [a for a in (self.w, self.scales, self.biases) if a is not None]


def quantize(w, fmt: str, bits: int = 4, group_size: int = 64) -> QW:
    if fmt == "bf16":
        return QW("bf16", w.astype(mx.bfloat16))
    if fmt == "affine":
        out = mx.quantize(w, group_size=group_size, bits=bits)
        wq, sc, bi = (*out, None)[:3] if len(out) == 2 else out
        return QW("affine", wq, sc, bi, bits, group_size)
    if fmt == "mxfp4":
        out = mx.quantize(w, mode="mxfp4")  # group 32, e8m0 scales; returns (w, scales)
        return QW("mxfp4", out[0], out[1], None, 4, 32)
    raise ValueError(fmt)


def _qkw(q: QW) -> dict:
    kw = {"transpose": True, "group_size": q.group_size, "bits": q.bits}
    if q.fmt == "mxfp4":
        kw["mode"] = "mxfp4"
    return kw


def matmul(x, q: QW):
    """x @ W.T for a plain or quantized W."""
    if q.fmt == "bf16":
        return x @ mx.swapaxes(q.w, -1, -2)
    if q.biases is None:
        return mx.quantized_matmul(x, q.w, q.scales, **_qkw(q))
    return mx.quantized_matmul(x, q.w, q.scales, q.biases, **_qkw(q))


def gather_matmul(x, q: QW, idx, sorted_indices: bool = False):
    """Expert-gathered matmul: x [M, k_or_1, 1, in], q.w [N, out, in], idx [M, k] -> [M, k, 1, out]."""
    if q.fmt == "bf16":
        return mx.gather_mm(x, mx.swapaxes(q.w, -1, -2), rhs_indices=idx, sorted_indices=sorted_indices)
    kw = _qkw(q)
    return mx.gather_qmm(x, q.w, q.scales, q.biases, rhs_indices=idx, sorted_indices=sorted_indices, **kw)


def dequantize(q: QW):
    if q.fmt == "bf16":
        return q.w
    kw = {"group_size": q.group_size, "bits": q.bits}
    if q.fmt == "mxfp4":
        kw["mode"] = "mxfp4"
        return mx.dequantize(q.w, q.scales, **kw)
    return mx.dequantize(q.w, q.scales, q.biases, **kw)


def supports_mxfp4() -> bool:
    try:
        w = mx.random.normal((64, 64)).astype(mx.bfloat16)
        q = quantize(w, "mxfp4")
        mx.eval(matmul(mx.ones((1, 64), dtype=mx.bfloat16), q))
        return True
    except Exception:
        return False


# ---- timing ---------------------------------------------------------------------------------------

def sync():
    if hasattr(mx, "synchronize"):
        mx.synchronize()


def bench_interleaved(fns: dict, iters: int = 10, rounds: int = 5, warmup: int = 3) -> dict:
    """Time each zero-arg callable (returning arrays to eval). Variants are interleaved round by round so
    thermal drift hits all of them alike. Returns seconds per call: min, median and CV over rounds."""
    for f in fns.values():
        for _ in range(warmup):
            mx.eval(f())
    sync()
    per = {k: [] for k in fns}
    for _ in range(rounds):
        for name, f in fns.items():
            sync()
            t0 = time.perf_counter()
            for _ in range(iters):
                mx.eval(f())
            sync()
            per[name].append((time.perf_counter() - t0) / iters)
    out = {}
    for name, ts in per.items():
        med = statistics.median(ts)
        cv = statistics.pstdev(ts) / statistics.mean(ts) if len(ts) > 1 else 0.0
        out[name] = {"min_s": min(ts), "median_s": med, "cv": cv, "rounds": len(ts), "iters": iters}
    return out


def routing(M: int, n_experts: int, k: int, overlap: float, rng: random.Random) -> list[list[int]]:
    """Top-k expert ids per token. Token t > 0 reuses each of token t-1's experts with prob `overlap`
    (a crude temporal-locality knob; 0 = independent uniform routing, the worst case for the union)."""
    rows = []
    for t in range(M):
        chosen: list[int] = []
        if t > 0 and overlap > 0:
            for e in rows[-1]:
                if rng.random() < overlap and e not in chosen:
                    chosen.append(e)
        pool = [e for e in range(n_experts) if e not in chosen]
        chosen += rng.sample(pool, k - len(chosen))
        rows.append(chosen[:k])
    return rows


def emit(rec: dict, fh=None):
    line = json.dumps(rec, default=str)
    if fh is not None:
        fh.write(line + "\n")
        fh.flush()


def die(msg: str):
    print(msg, file=sys.stderr)
    sys.exit(2)
