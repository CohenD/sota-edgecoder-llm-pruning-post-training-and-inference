"""Portable incremental-decoding runtime for DeepSeek-V4.1-Flash(-1214), with physically pruned experts.

Method code only: no expert-subset data, no results.

What it is
----------
* The pinned, unmodified reference ``inference/model.py`` / ``engram.py`` drive the forward pass
  (``Block``, ``Attention`` with its window / compressor / indexer caches, hyper-connections, Engram
  gating). The reference's ``kernel`` module (tilelang, FP8 tensor cores, i.e. sm89+) is replaced
  by portable PyTorch shims, so the same code runs on CPU, A100 (sm80) or Blackwell.
* Numerics follow the reference GEMM contract: activations are FP8-quantised per 32 values with a
  power-of-two scale (``act_quant``), weights are the stored FP8 / MXFP4 values times their E8M0
  scales (both exact in bf16), products are accumulated in fp32 and returned in bf16. Only the
  summation order differs from the tilelang kernels.
* Weights are read straight from Hub byte ranges through the expert-pruning builder's plan
  (:mod:`edgecoder.flagship.prune_checkpoint`), so a pruned model is assembled in memory without
  writing a checkpoint. Non-uniform per-layer counts need no padding.
* Routed experts stay packed (MXFP4 + E8M0, 18,800,640 B each) and are dequantised on the fly for
  the experts a step selects; the dense spine is dequantised once to bf16.
* Routing: the reference gate (sqrt-softplus scores, selection bias, renormalised unbiased weights
  x route_scale) with a deterministic lowest-id tie-break (stable sort) and an optional
  row-count-independent gate GEMM (one gemv per expert row), so pruned == masked can hold bit for
  bit on CPU.
* Engram rows are fetched on demand by HTTP range with an LRU; this is a functional-testing
  workaround (network latency per decode step), not a deployment design. Network, cache and compute
  are instrumented separately.
* DSpark (``mtp.*``) is not loaded. :meth:`V41Runtime.forward` can capture the target-layer hidden
  states the draft head reads (``capture_dspark``); :meth:`V41Runtime.draft` is the hook.
"""

from __future__ import annotations

import collections
import concurrent.futures as cf
import contextlib
import errno
import http.client
import importlib.util
import json
import os
import random
import ssl
import sys
import threading
import time
import types
import urllib.parse
from collections.abc import Callable, Iterable

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from edgecoder.flagship import prune_checkpoint as P

REPO = "deepseek-ai/DeepSeek-V4.1-Flash-1214"
REV = "1589ebaad349c28fa53ee02584ff0b48c1728522"
BF16, F32 = torch.bfloat16, torch.float32
EXPERT_BYTES = 18_800_640  # one routed expert, w1/w2/w3 MXFP4 weights + E8M0 scales
EXPERT_PARTS = ("w1", "w2", "w3")
REF_FILES = ("inference/model.py", "inference/engram.py", "inference/config.json", "config.json",
             "tokenizer.json", "tokenizer_config.json")

# ============================================================================ HTTP range reads


def _ssl_ctx() -> ssl.SSLContext:
    ctx = ssl.create_default_context()
    for p in (os.environ.get("SSL_CERT_FILE"), os.environ.get("REQUESTS_CA_BUNDLE")):
        if p and os.path.exists(p):
            ctx.load_verify_locations(p)
            break
    return ctx


class _Conn:
    def __init__(self, host: str, ctx: ssl.SSLContext, proxy, timeout: float):
        self.host, self.ctx, self.proxy, self.timeout = host, ctx, proxy, timeout
        self.c = None

    def request(self, path: str, headers: dict) -> tuple[int, dict, bytes]:
        err = None
        for attempt in range(5):
            try:
                if self.c is None:
                    if self.proxy is not None and self.proxy.hostname:
                        self.c = http.client.HTTPSConnection(self.proxy.hostname, self.proxy.port, context=self.ctx,
                                                             timeout=self.timeout)
                        self.c.set_tunnel(self.host, 443)
                    else:
                        self.c = http.client.HTTPSConnection(self.host, 443, context=self.ctx, timeout=self.timeout)
                self.c.request("GET", path, headers=headers)
                r = self.c.getresponse()
                return r.status, {k.lower(): v for k, v in r.getheaders()}, r.read()
            except (http.client.HTTPException, OSError) as e:
                err = e
                self.c = None
                time.sleep(0.5 * (attempt + 1))
        raise OSError(f"request failed after retries: {self.host}{path[:80]}: {err}")


_RETRY_STATUS = (429, 502, 503, 504)


class RangeReader:
    """Byte-range reads of a pinned Hub revision over persistent per-thread connections.

    The signed CDN location of each file is resolved once and refreshed on failure or after 30 min.
    Every read is attributed to a category (``weights``, ``engram``, ...) with bytes, request count and
    wall seconds, so network traffic can be reported apart from compute. Only public identifiers
    (repo id, revision, file names) are sent."""

    def __init__(self, repo: str = REPO, revision: str = REV, host: str = "huggingface.co",
                 user_agent: str = "edgecoder-runtime/0.1", timeout: float = 120.0):
        self.repo, self.rev, self.host, self.ua, self.timeout = repo, revision, host, user_agent, timeout
        px = os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy") or ""
        self.proxy = urllib.parse.urlparse(px) if px else None
        self.ctx = _ssl_ctx()
        self._tl = threading.local()
        self._signed: dict[str, tuple[str, str, float]] = {}
        self._lock = threading.Lock()
        self.stats: dict[str, dict] = collections.defaultdict(lambda: {"bytes": 0, "requests": 0, "seconds": 0.0})
        self.max_backoffs, self.backoff_base, self.backoff_cap = 8, 2.0, 60.0  # waits land in stats['backoff']
        self.ratelimit_cap = 330.0  # a server-announced reset (RateLimit t=, 5-min windows) is honoured up to this
        # Pacing: at most ``max_rps`` request starts per second over all threads (None: unpaced). The first 429 of an
        # episode (one arriving after the previous pause ended) halves it, down to ``min_rps``; after
        # ``recover_s`` without a 429 it grows x1.25 back towards the value it had before the first 429. A 429 also
        # pauses every thread until the announced (or backed-off) reset.
        self.max_rps: float | None = None
        self.min_rps, self.recover_s = 20.0, 300.0
        self._rps_ceiling: float | None = None
        self._last_429 = 0.0
        self._next_slot = 0.0
        self._pause_until = 0.0
        self._wait_until = 0.0  # end of the latest recorded wait (wall-clock union of overlapping waits)
        self._throttle_until = 0.0

    def _conn(self, host: str) -> _Conn:
        d = getattr(self._tl, "conns", None)
        if d is None:
            d = self._tl.conns = {}
        if host not in d:
            d[host] = _Conn(host, self.ctx, self.proxy, self.timeout)
        return d[host]

    def _resolve(self, fname: str, force: bool = False) -> tuple[str, str]:
        with self._lock:
            s = self._signed.get(fname)
            if s and not force and time.time() - s[2] < 1800:
                return s[0], s[1]
        path = f"/{self.repo}/resolve/{self.rev}/{urllib.parse.quote(fname)}"
        for attempt in range(self.max_backoffs + 1):
            self._throttle()
            st, hd, _ = self._conn(self.host).request(path, {"User-Agent": self.ua, "Range": "bytes=0-0"})
            if st not in _RETRY_STATUS or attempt == self.max_backoffs:
                break
            self._backoff(attempt, hd, st, "resolve")
        if st in (301, 302, 303, 307, 308):
            u = urllib.parse.urlparse(urllib.parse.urljoin(f"https://{self.host}{path}", hd["location"]))
            host, p = u.netloc, u.path + ("?" + u.query if u.query else "")
        elif st in (200, 206):
            host, p = self.host, path
        else:
            raise OSError(f"resolve {fname}: HTTP {st}")
        with self._lock:
            self._signed[fname] = (host, p, time.time())
        return host, p

    def _union_wait(self, start: float, end: float) -> float:
        """Wall seconds of [start, end) not already covered by earlier recorded waits (caller holds the lock)."""
        add = max(0.0, end - max(start, self._wait_until))
        self._wait_until = max(self._wait_until, end)
        return add

    def _throttle(self) -> None:
        """Wait for a global pause (after a 429) to end and for this request's pacing slot."""
        with self._lock:
            now = time.time()
            t = max(now, self._pause_until)
            if (self.max_rps and self._rps_ceiling and self.max_rps < self._rps_ceiling
                    and now - self._last_429 > self.recover_s):
                self.max_rps = min(self._rps_ceiling, self.max_rps * 1.25)
                self._last_429 = now  # next step up after another quiet period
                self.stats["backoff"]["max_rps_now"] = self.max_rps
            if self.max_rps:
                t = max(t, self._next_slot)
                self._next_slot = t + 1.0 / self.max_rps
            wait = t - now
            if wait > 1e-3:
                s = self.stats["throttle"]
                s["requests"] += 1
                s["seconds"] += wait
                s["wall_s"] = s.get("wall_s", 0.0) + max(0.0, t - max(now, self._throttle_until))
                self._throttle_until = max(self._throttle_until, t)
        if wait > 1e-3:
            time.sleep(wait)

    def _backoff(self, attempt: int, headers: dict, status: int = 0, where: str = "cdn") -> None:
        """Wait before retrying a 429/5xx. The wait is the server's reset when announced (``RateLimit: ...;t=<s>``,
        then ``Retry-After: <s>``), else exponential with jitter (capped at ``backoff_cap``). A 429 pauses all
        threads until then and halves the pacing rate. Counted in stats['backoff']: ``requests`` (waits),
        ``seconds`` (summed over threads), ``wall_s`` (wall-clock union), ``by_status``, first header samples."""
        rl = headers.get("ratelimit", "")
        t_reset = None
        for part in rl.split(";"):
            k, _, v = part.strip().partition("=")
            if k == "t" and v.strip().isdigit():
                t_reset = float(v)
        ra = headers.get("retry-after", "").strip()
        if t_reset is not None:
            wait = min(t_reset + random.random(), self.ratelimit_cap)
        elif ra.isdigit():
            wait = min(float(ra), self.ratelimit_cap)
        else:
            wait = min(self.backoff_base * 2 ** attempt * (0.5 + random.random()), self.backoff_cap)
        with self._lock:
            now = time.time()
            if status == 429:
                if self.max_rps and now >= self._pause_until:  # once per episode, not once per in-flight request
                    self._rps_ceiling = self._rps_ceiling or self.max_rps
                    self.max_rps = max(self.min_rps, self.max_rps / 2)
                self._last_429 = now
                self._pause_until = max(self._pause_until, now + wait)
            b = self.stats["backoff"]
            b["requests"] += 1
            b["seconds"] += wait
            b["wall_s"] = b.get("wall_s", 0.0) + self._union_wait(now, now + wait)
            key = f"{status}@{where}"
            b.setdefault("by_status", {})[key] = b.get("by_status", {}).get(key, 0) + 1
            smp = b.setdefault("samples", [])
            if len(smp) < 4:  # server headers only (rate-limit policy, cache, retry hints); no request data
                smp.append({"t": round(now, 1), "status": status, "where": where, "wait_s": round(wait, 2),
                            **{k: v for k, v in headers.items()
                               if k.startswith(("ratelimit", "retry-after", "x-cache", "server", "via"))}})
            if self.max_rps:
                b["max_rps_now"] = self.max_rps
        time.sleep(wait)

    def get(self, fname: str, start: int, end: int, cat: str = "weights") -> bytes:
        """Bytes [start, end) of a repo file."""
        if end <= start:
            return b""
        t0 = time.time()
        st, force, backoffs = None, False, 0
        for _ in range(4 + self.max_backoffs):
            host, p = self._resolve(fname, force=force)
            self._throttle()
            st, hd, body = self._conn(host).request(p, {"User-Agent": self.ua, "Range": f"bytes={start}-{end - 1}"})
            if st in _RETRY_STATUS and backoffs < self.max_backoffs:  # rate limit / overload: wait, keep the link
                self._backoff(backoffs, hd, st, "resolve" if host == self.host else "cdn")
                backoffs += 1
                force = False
                continue
            force = True  # anything else (expired signed link, short body, ...): re-resolve once more
            if st == 206 and len(body) == end - start:
                with self._lock:
                    s = self.stats[cat]
                    s["bytes"] += len(body)
                    s["requests"] += 1
                    s["seconds"] += time.time() - t0
                return body
            if st == 200:
                raise OSError("server ignored Range (would download the whole file)")
        raise OSError(f"range read failed {fname} [{start},{end}): HTTP {st}")

    def get_file(self, fname: str) -> bytes:
        host, p = self._resolve(fname)
        st, _, body = self._conn(host).request(p, {"User-Agent": self.ua})
        if st != 200:
            host, p = self._resolve(fname, force=True)
            st, _, body = self._conn(host).request(p, {"User-Agent": self.ua})
        if st != 200:
            raise OSError(f"GET {fname}: HTTP {st}")
        return body

    def snapshot(self) -> dict:
        with self._lock:
            return {k: {kk: (dict(vv) if isinstance(vv, dict) else list(vv) if isinstance(vv, list) else vv)
                        for kk, vv in v.items()} for k, v in self.stats.items()}


def hub_source(reader: RangeReader, workers: int = 32, chunk: int = 8 << 20) -> P.HubSource:
    """The builder's Source over :class:`RangeReader` (category ``weights``)."""
    src = P.HubSource(reader.repo, reader.rev, read_range=lambda f, s, e: reader.get(f, s, e, "weights"),
                      workers=workers, chunk=chunk)
    src.read_json = lambda rel: json.loads(reader.get_file(rel))  # type: ignore[method-assign]
    return src


def fetch_reference(reader: RangeReader, dest: str) -> str:
    """Download the pinned reference code, configs and tokenizer files (a few MB) into ``dest``."""
    for f in REF_FILES:
        out = os.path.join(dest, f)
        if not os.path.exists(out):
            os.makedirs(os.path.dirname(out), exist_ok=True)
            data = reader.get_file(f)
            with open(out + ".partial", "wb") as fh:
                fh.write(data)
            os.replace(out + ".partial", out)
    return dest


# ============================================================================ portable kernel shims


def _round_scale_pow2(v: torch.Tensor) -> torch.Tensor:
    """kernel.py fast_round_scale: 2**ceil(log2(v)) by IEEE bit manipulation (v fp32, > 0)."""
    bits = v.contiguous().view(torch.int32)
    e = ((bits >> 23) & 0xFF) - 127 + ((bits & 0x7FFFFF) != 0).to(torch.int32)
    return ((e + 127) << 23).view(torch.float32)


# The activation-quant shims work on at most this many elements at a time. Every output element depends only on its
# own 32/128-element block (amax is exact; the rest is elementwise), so the chunking changes no bit, and the fp32
# temporaries (~13 bytes per element unchunked) stay ~50 MB instead of ~0.7 GB for a batched prefill's attention
# output (8 x 214 tokens x 32768).
QUANT_CHUNK = 1 << 22


def _row_chunks(rows: int, n: int):
    step = max(1, QUANT_CHUNK // max(1, n))
    for r0 in range(0, rows, step):
        yield r0, min(rows, r0 + step)


def _act_quant_rows(x2: torch.Tensor, block_size: int, scale_fmt) -> tuple[torch.Tensor, torch.Tensor]:
    """[r, n] -> FP8 E4M3 [r, n/b, b] and fp32 scales [r, n/b, 1] (kernel.py act_quant math)."""
    n = x2.size(-1)
    xf = x2.float().unflatten(-1, (n // block_size, block_size))
    amax = xf.abs().amax(-1, keepdim=True).clamp_min(1e-4)
    s = _round_scale_pow2(amax * (1.0 / 448.0)) if scale_fmt is not None else amax * (1.0 / 448.0)
    return (xf / s).clamp(-448.0, 448.0).to(torch.float8_e4m3fn), s


def act_quant(x, block_size=128, scale_fmt=None, scale_dtype=torch.float32, inplace=False):
    """kernel.py act_quant: per-block FP8 E4M3, amax floored at 1e-4, power-of-two scale with scale_fmt.
    Row-chunked (``QUANT_CHUNK``); bit-identical to the one-shot form."""
    n = x.size(-1)
    assert n % block_size == 0
    if inplace and not x.is_contiguous():  # not used by model.py; the one-shot form
        y, s = _act_quant_rows(x, block_size, scale_fmt)
        x.copy_((y.float() * s).to(x.dtype).flatten(-2))
        return x
    x2 = x.view(-1, n) if x.is_contiguous() else x.reshape(-1, n)
    if inplace:
        for r0, r1 in _row_chunks(x2.size(0), n):
            y, s = _act_quant_rows(x2[r0:r1], block_size, scale_fmt)
            x2[r0:r1].copy_((y.float() * s).to(x.dtype).flatten(-2))
        return x
    yo = torch.empty(x2.shape, dtype=torch.float8_e4m3fn, device=x.device)
    so = torch.empty(x2.size(0), n // block_size, dtype=torch.float32, device=x.device)
    for r0, r1 in _row_chunks(x2.size(0), n):
        y, s = _act_quant_rows(x2[r0:r1], block_size, scale_fmt)
        yo[r0:r1] = y.flatten(-2)
        so[r0:r1] = s.squeeze(-1)
    return yo.view(x.shape), so.view(*x.shape[:-1], n // block_size)


def fp8_qdq_bf16(x: torch.Tensor) -> torch.Tensor:
    """qlinear's activation path: FP8 quantise per 32 (ue8m0 scale) and dequantise to bf16, row-chunked. Same bits
    as ``act_quant(x, 32, "ue8m0", inplace=False)`` followed by the multiply, without full-size fp32 temporaries."""
    n = x.size(-1)
    x2 = x.reshape(-1, n)
    out = torch.empty(x2.shape, dtype=BF16, device=x.device)
    for r0, r1 in _row_chunks(x2.size(0), n):
        y, s = _act_quant_rows(x2[r0:r1].to(BF16), 32, "ue8m0")
        out[r0:r1] = (y.float() * s).flatten(-2).to(BF16)
    return out.view(x.shape)


def _fp4_round(v: torch.Tensor) -> torch.Tensor:
    """Round-to-nearest-even onto the E2M1 grid {0, .5, 1, 1.5, 2, 3, 4, 6} (|v| <= 6)."""
    a = v.abs()
    step = torch.where(a < 2, 0.5, torch.where(a < 4, 1.0, 2.0))
    return torch.copysign(torch.round(a / step) * step, v)


def fp4_act_quant(x, block_size=32, inplace=False, scale_dtype=torch.float8_e8m0fnu):
    """kernel.py fp4_quant (model.py only uses the in-place quantise-dequantise form)."""
    assert inplace, "model.py only uses the in-place form"
    n = x.size(-1)

    def qdq(xc):
        xf = xc.float().unflatten(-1, (n // block_size, block_size))
        amax = xf.abs().amax(-1, keepdim=True)
        if scale_dtype == torch.float8_e4m3fn:
            amax = amax.clamp_min(6 * 2.0**-9)
            s = (amax / 6.0).to(torch.float8_e4m3fn).float()
        else:
            amax = amax.clamp_min(6 * 2.0**-126)
            s = _round_scale_pow2(amax * (1.0 / 6.0))
        q = _fp4_round((xf / s).clamp(-6.0, 6.0))
        xc.copy_((q * s).to(x.dtype).flatten(-2))

    if not x.is_contiguous():  # not used by model.py; the one-shot form
        qdq(x)
        return x
    x2 = x.view(-1, n)  # row-chunked like act_quant: per-block math, bit-identical
    for r0, r1 in _row_chunks(x2.size(0), n):
        qdq(x2[r0:r1])
    return x


# Left-padded batches (batched decode across prompts of different length). ``pad`` = per-row number of leading pad
# tokens; ``ctx`` = (compress_ratio, start_pos, seqlen, window) of the Attention call in progress, set by a forward
# pre-hook. sparse_attn then drops every KV slot that holds a pad position (window ring or compressed group).
PAD_STATE: dict = {"pad": None, "ctx": None}


def _attn_ctx_hook(module, args):
    PAD_STATE["ctx"] = (module.compress_ratio, int(args[1]), int(args[0].size(1)), module.window_size)


def _dspark_ctx_hook(module, args):
    """DSparkAttention.forward(x, start_pos, main_x): its KV is [ring of main-model positions ; draft block]."""
    PAD_STATE["ctx"] = ("dspark", int(args[1]), module.window_size)


def mask_pad_indices(topk_idxs: torch.Tensor, n_kv: int, pad: torch.Tensor, ctx) -> torch.Tensor:
    """Set to -1 every index that refers to a pad position of its row. Window part: indices < offset (prefill:
    absolute position; decode: ring slot of the window cache). Compressed part: group c covers positions
    [c*ratio, (c+1)*ratio); it is a pad group when (c+1)*ratio <= pad (pads are a multiple of every ratio, so no
    group mixes pad and real tokens).

    DSpark decode (ctx ``("dspark", start_pos, window)``, inference/model.py:L1022-L1031, L1066-L1068): indices
    below ``window`` are ring slots, slot j holding main position ``sp - (sp - j) mod window`` (slot sp % window
    was just written); a slot is masked when that position is a pad. The draft-block slots are never pads."""
    if ctx[0] == "dspark":
        _, sp, win = ctx
        idx = topk_idxs.long()
        pb = pad.to(idx.device).view(-1, 1, 1)
        bad = (idx >= 0) & (idx < win) & (sp - torch.remainder(sp - idx, win) < pb)
        return torch.where(bad, torch.full_like(topk_idxs, -1), topk_idxs)
    ratio, sp, seqlen, win = ctx
    n_comp = (sp + seqlen) // ratio if ratio else 0
    off = n_kv - n_comp
    idx = topk_idxs.long()
    pb = pad.to(idx.device).view(-1, 1, 1)
    pos = idx if sp == 0 else sp - torch.remainder(sp - idx, win)
    bad = (idx >= 0) & (idx < off) & (pos < pb)
    if ratio:
        bad |= (idx >= off) & ((idx - off + 1) * ratio <= pb)
    return torch.where(bad, torch.full_like(topk_idxs, -1), topk_idxs)


def sparse_attn(q, kv, attn_sink, topk_idxs, softmax_scale, q_chunk=64):
    """kernel.py sparse_attn: gathered-index attention with a per-head sink in the denominator. fp32 QK^T
    and PV, P cast to bf16 before PV, index -1 contributes nothing, running max floored at -1e30."""
    if PAD_STATE["pad"] is not None:
        topk_idxs = mask_pad_indices(topk_idxs, kv.size(1), PAD_STATE["pad"], PAD_STATE["ctx"])
    b, m, h, _ = q.shape
    o = torch.empty_like(q)
    sink = attn_sink.float()
    if b > 1 and b * m <= q_chunk:  # batched decode: one gather + two bmm's for all rows (same math per row)
        idx = topk_idxs.to(device=kv.device, dtype=torch.long).reshape(b * m, -1)
        valid = idx >= 0
        rows = torch.arange(b, device=kv.device).repeat_interleave(m).unsqueeze(-1)
        g = kv[rows, idx.clamp_min(0)].float() * valid.unsqueeze(-1)  # [b*m, K, d]
        qq = q.reshape(b * m, h, -1).float()
        s = torch.bmm(qq, g.transpose(1, 2)) * softmax_scale
        s = s.masked_fill(~valid.unsqueeze(1), float("-inf"))
        mx = s.amax(-1, keepdim=True).clamp_min(-1e30)
        p = torch.exp(s - mx)
        denom = p.sum(-1) + torch.exp(sink.view(1, h) - mx.squeeze(-1))
        out = torch.bmm(p.to(BF16).float(), g) / denom.unsqueeze(-1)
        return out.to(q.dtype).view_as(q)
    for bi in range(b):
        for m0 in range(0, m, q_chunk):
            m1 = min(m, m0 + q_chunk)
            idx = topk_idxs[bi, m0:m1].to(device=kv.device, dtype=torch.long)
            valid = idx >= 0
            g = kv[bi][idx.clamp_min(0)].float() * valid.unsqueeze(-1)
            qq = q[bi, m0:m1].float()
            s = torch.bmm(qq, g.transpose(1, 2)) * softmax_scale
            s = s.masked_fill(~valid.unsqueeze(1), float("-inf"))
            mx = s.amax(-1, keepdim=True).clamp_min(-1e30)
            p = torch.exp(s - mx)
            denom = p.sum(-1) + torch.exp(sink.view(1, h) - mx.squeeze(-1))
            out = torch.bmm(p.to(BF16).float(), g) / denom.unsqueeze(-1)
            o[bi, m0:m1] = out.to(q.dtype)
    return o


def hc_split_sinkhorn(mixes, hc_scale, hc_base, hc_mult=4, sinkhorn_iters=20, eps=1e-6):
    """kernel.py hc_split_sinkhorn."""
    hc = hc_mult
    m = mixes.float()
    pre = torch.sigmoid(m[..., :hc] * hc_scale[0] + hc_base[:hc]) + eps
    post = 2 * torch.sigmoid(m[..., hc:2 * hc] * hc_scale[1] + hc_base[hc:2 * hc])
    comb = (m[..., 2 * hc:] * hc_scale[2] + hc_base[2 * hc:]).unflatten(-1, (hc, hc))
    comb = comb.softmax(-1) + eps
    comb = comb / (comb.sum(-2, keepdim=True) + eps)
    for _ in range(sinkhorn_iters - 1):
        comb = comb / (comb.sum(-1, keepdim=True) + eps)
        comb = comb / (comb.sum(-2, keepdim=True) + eps)
    return pre, post, comb


def enable_fused_hc(M) -> None:
    """Swap the eager Sinkhorn shim for a torch.compile'd one in the loaded reference module (process-wide).

    Eager, the 20-iteration Sinkhorn on a [B, S, 4, 4] matrix is ~160 tiny ops per call, two calls per layer:
    about 40% of all ops of a decode step at batch 1, i.e. pure launch overhead on a GPU. Compiled it fuses to a
    few kernels. Same math; reductions may differ in the last ulp (not bitwise)."""
    if getattr(M, "_fused_hc", False):
        return
    comp = torch.compile(hc_split_sinkhorn, fullgraph=True, dynamic=False)
    state = {"ok": True}

    def hc(mixes, *a):
        # decode steps only ([B, 1, .], few distinct B); prefill shapes vary and are not launch-bound: eager
        if state["ok"] and mixes.dim() == 3 and mixes.shape[1] == 1:
            try:
                return comp(mixes, *a)
            except Exception:  # e.g. recompile limit: fall back to eager for good
                state["ok"] = False
        return hc_split_sinkhorn(mixes, *a)

    M.hc_split_sinkhorn = hc
    M._fused_hc = True


def _no_raw_gemm(*a, **k):
    raise NotImplementedError("raw FP8/FP4 GEMMs are bypassed by qlinear(); weights are pre-dequantised")


def qlinear(x, weight, bias=None):
    """Replacement for model.py ``linear()``: for quantised weights (``weight.qkind`` set) the activation is
    FP8-quantised per 32 with a power-of-two scale, as in the reference GEMM path, then multiplied by the
    exactly dequantised bf16 weight (fp32 accumulation, bf16 out)."""
    assert bias is None
    if getattr(weight, "qkind", None) is None:
        return F.linear(x, weight)
    xd = fp8_qdq_bf16(x)
    if getattr(weight, "packed_scale", None) is not None:  # FP8-stored spine: same bf16 values, made per call
        return F.linear(xd, deq_fp8_blocks(weight, weight.packed_scale))
    return F.linear(xd, weight)


# ============================================================================ dequantisation

_FP4 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
                    dtype=BF16)
# byte -> (low nibble, high nibble) as two bf16 packed in one int32 (low nibble = first element)
_LUT2_CPU = torch.stack([_FP4[torch.arange(256) & 15], _FP4[torch.arange(256) >> 4]], -1).contiguous().view(
    torch.int32).view(256, 1)
_LUTS: dict = {}


def _lut(device) -> torch.Tensor:
    key = str(device)
    if key not in _LUTS:
        _LUTS[key] = _LUT2_CPU.to(device)
    return _LUTS[key]


def e8m0_to_f32(s: torch.Tensor) -> torch.Tensor:
    """E8M0 bytes -> fp32 2**(e-127) by bit manipulation (portable; e == 0 gives the subnormal 2**-127)."""
    e = s.view(torch.uint8).to(torch.int32)
    f = (e << 23).view(torch.float32)
    return torch.where(e == 0, torch.full_like(f, 2.0**-127), f)


def _e8m0_bf16(su: torch.Tensor) -> torch.Tensor:
    """E8M0 bytes -> bf16 2**(e-127), exact and branch-free: the exponent field is e; e == 0 is the bf16
    subnormal 2**-127 (bits 0x0040). No host sync (the old ``min() == 0`` test synchronised every call)."""
    si = su.to(torch.int16)
    return ((si << 7) | ((si == 0).to(torch.int16) << 6)).view(BF16)


def _deq_fp4_core(wu: torch.Tensor, su: torch.Tensor, lut_bf16: torch.Tensor) -> torch.Tensor:
    """uint8 [out, in/2] + uint8 [out, in/32] -> bf16 [out, in]. Every FP4 value times 2**k (k >= -127) is exact
    in bf16 (subnormals included), so a single bf16 multiply is exact."""
    out = wu.shape[0]
    lo = lut_bf16[(wu & 15).long()]
    hi = lut_bf16[(wu >> 4).long()]
    v = torch.stack([lo, hi], -1).view(out, -1, 32)
    return (v * _e8m0_bf16(su).unsqueeze(-1)).view(out, -1)


_DEQ = {"fn": None}


def enable_fused_deq() -> None:
    """Compile the FP4 dequantisation into one gather-multiply kernel (process-wide): reads the packed bytes and
    scales once and writes bf16 once, instead of ~4 full-size intermediate passes in eager mode. Exact."""
    if _DEQ["fn"] is None:
        _DEQ["fn"] = torch.compile(_deq_fp4_core, dynamic=True)


def deq_fp4(w: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """Packed E2M1 [out, in/2] (low nibble first) + E8M0 [out, in/32] -> bf16 [out, in] (exact)."""
    wu, su = w.view(torch.uint8), s.view(torch.uint8)
    if _DEQ["fn"] is not None:
        return _DEQ["fn"](wu, su, _lut1(w.device))
    out = w.shape[0]
    v = F.embedding(wu.int(), _lut(w.device)).view(torch.int32).view(BF16).view(out, -1, 32)
    return (v * _e8m0_bf16(su).unsqueeze(-1)).view(out, -1)


_LUT1: dict = {}


def _lut1(device) -> torch.Tensor:
    key = str(device)
    if key not in _LUT1:
        _LUT1[key] = _FP4.to(device)
    return _LUT1[key]


def deq_fp8(w: torch.Tensor, s: torch.Tensor, block: int = 32) -> torch.Tensor:
    """F8_E4M3 [out, in] + E8M0 [ceil(out/32), ceil(in/32)] -> bf16 (exact)."""
    o, i = w.shape
    w8 = w.view(torch.float8_e4m3fn)
    if o % block or i % block:
        sf = e8m0_to_f32(s).repeat_interleave(block, 0)[:o].repeat_interleave(block, 1)[:, :i]
        return (w8.float() * sf).to(BF16)
    sf = e8m0_to_f32(s)  # [o/32, i/32]: broadcast per block, row-chunked to bound the fp32 temporary
    out = torch.empty(o, i, dtype=BF16, device=w.device)
    rows = max(block, (1 << 22) // i // block * block)
    for r0 in range(0, o, rows):
        r1 = min(o, r0 + rows)
        blk = w8[r0:r1].float().view((r1 - r0) // block, block, i // block, block)
        out[r0:r1] = (blk * sf[r0 // block:r1 // block, None, :, None]).view(r1 - r0, i).to(BF16)
    return out


def deq_fp8_blocks(w: torch.Tensor, s: torch.Tensor, block: int = 32) -> torch.Tensor:
    """F8_E4M3 [out, in] + E8M0 [out/32, in/32] -> bf16 in one broadcast multiply (exact: every E4M3 value times a
    power of two is a bf16 value, rounded once from the fp32 product exactly as :func:`deq_fp8`). Shapes that are not
    multiples of 32 fall back to :func:`deq_fp8`."""
    o, i = w.shape
    if o % block or i % block:
        return deq_fp8(w, s, block)
    w8 = w.view(torch.float8_e4m3fn).view(o // block, block, i // block, block).to(BF16)
    # in place on the fresh bf16 copy: same multiply, one full-size temporary instead of two (Engram wkv: 315 MB)
    return w8.mul_(_e8m0_bf16(s.view(torch.uint8))[:, None, :, None]).view(o, i)


_ST_DTYPES = {"BF16": torch.bfloat16, "F32": torch.float32, "F16": torch.float16, "F8_E4M3": torch.float8_e4m3fn,
              "F8_E8M0": torch.uint8, "I8": torch.uint8, "U8": torch.uint8, "I64": torch.int64, "I32": torch.int32}


def to_tensor(raw: bytes, dtype: str, shape) -> torch.Tensor:
    return torch.frombuffer(bytearray(raw), dtype=_ST_DTYPES[dtype]).reshape(shape)


# ============================================================================ reference modules


def load_reference(ref_dir: str):
    """Import the pinned ``model.py`` / ``engram.py`` with the portable kernel shims. Vision is stubbed out
    (text-only). Returns (model_module, engram_module)."""
    kern = types.ModuleType("kernel")
    kern.act_quant, kern.fp4_act_quant = act_quant, fp4_act_quant
    kern.fp8_gemm = kern.fp4_gemm = _no_raw_gemm
    kern.sparse_attn, kern.hc_split_sinkhorn = sparse_attn, hc_split_sinkhorn
    sys.modules["kernel"] = kern
    ip = types.ModuleType("image_processor")
    ip.IMAGE, ip.IMAGE_END, ip.IMAGE_NEW_LINE, ip.IMAGE_START = 0, 1, 2, 3
    sys.modules["image_processor"] = ip
    vis = types.ModuleType("vision")

    class _NoVision(nn.Module):
        def __init__(self, *a, **k):
            raise RuntimeError("vision disabled")

    vis.ViT = vis.Aligner = _NoVision
    sys.modules["vision"] = vis
    mods = {}
    for name in ("engram", "model"):
        spec = importlib.util.spec_from_file_location(name, os.path.join(ref_dir, "inference", f"{name}.py"))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        mods[name] = mod
    M = mods["model"]
    M.linear = qlinear
    M.world_size, M.rank, M.default_dtype = 1, 0, torch.float8_e4m3fn
    return M, mods["engram"]


def make_args(M, cfg: dict, max_seq_len: int, max_batch: int):
    """ModelArgs from an (optionally pruned) inference config. A per-layer expert-count list
    (``n_routed_experts_per_layer``) is honoured through a get_moe_config override (the 3-line change a
    non-uniform expert-subset needs in the reference, inference/model.py:L142-L149)."""
    cfg = dict(cfg)
    per = cfg.pop("n_routed_experts_per_layer", None)
    cfg.update(max_batch_size=max_batch, max_seq_len=max_seq_len, vision_n_layers=0)
    args = M.ModelArgs(**{k: v for k, v in cfg.items() if k in M.ModelArgs.__dataclass_fields__})
    if per is not None:
        base = M.ModelArgs.get_moe_config

        def gmc(layer_id, _a=args, _per=per):
            return (_per[layer_id], _a.n_activated_experts) if layer_id < _a.n_layers else base(_a, layer_id)

        args.get_moe_config = gmc
    return args


# ============================================================================ routing


def rowdot_linear(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """x @ w.T as one gemv per output row, so every logit's reduction is the same call whatever the
    number of rows (BLAS sgemm may block differently for a sliced gate)."""
    return torch.stack([torch.mv(x, w[i]) for i in range(w.shape[0])], dim=-1)


def route(x: torch.Tensor, weight_f32: torch.Tensor, bias: torch.Tensor, topk: int, route_scale: float,
          norm_topk_prob: bool = True, gate_temp: float = 1.0, allowed: torch.Tensor | None = None,
          tiebreak: str = "stable", gate_gemm: str = "blas") -> tuple[torch.Tensor, torch.Tensor]:
    """Reference ``Gate.forward`` (inference/model.py:L811-L829, sqrt-softplus, text bias) with
    * ``allowed``: bool [n_experts]; excluded experts get a -inf biased score (masked-native arm);
    * ``tiebreak='stable'``: exact ties in score+bias go to the lowest expert index (invariant under the
      order-preserving renumbering of a pruned layer); ``'topk'`` = torch.topk (order unspecified);
    * ``gate_gemm='rowdot'``: row-count-independent logits (see :func:`rowdot_linear`)."""
    xf = x.float()
    logits = rowdot_linear(xf, weight_f32) if gate_gemm == "rowdot" else F.linear(xf, weight_f32)
    scores = F.softplus(logits / gate_temp).sqrt()
    biased = scores + bias
    if allowed is not None:
        biased = biased.masked_fill(~allowed, float("-inf"))
    if tiebreak == "stable":
        indices = torch.sort(biased, dim=-1, descending=True, stable=True).indices[:, :topk]
    else:
        indices = biased.topk(topk, dim=-1)[1]
    weights = scores.gather(1, indices)
    if norm_topk_prob and topk > 1:
        weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
    weights = weights * route_scale
    return weights, indices


# ============================================================================ experts


class ExpertStore:
    """Packed routed experts of one model. ``expert(L, i)`` returns the six packed tensors of local expert i
    (w1, w2, w3 weights as uint8 [out, in/2]; their E8M0 scales as uint8 [out, in/32]) on the compute device."""

    def expert(self, L: int, i: int) -> tuple[torch.Tensor, ...]:
        raise NotImplementedError

    def resident_bytes(self) -> int:
        return 0


def _experts_stacked(store: ExpertStore, L: int, ids: list[int]) -> list[torch.Tensor]:
    """The six packed parts of several experts stacked [g, ...] (index_select for a resident store; a store with
    a batched ``experts(L, ids)`` gets all ids in one call)."""
    if type(store) is ResidentExpertStore:
        it = torch.tensor(ids, device=store.device)
        return [t.index_select(0, it) for t in store.layers[L]]
    batched = getattr(store, "experts", None)
    per = batched(L, ids) if batched is not None else [store.expert(L, i) for i in ids]
    return [torch.stack([p[k] for p in per]) for k in range(6)]


class ResidentExpertStore(ExpertStore):
    """All kept experts of every layer resident on one device, packed (no padding: per-layer counts)."""

    def __init__(self, device):
        self.device = torch.device(device)
        self.layers: dict[int, list[torch.Tensor]] = {}

    def allocate(self, L: int, n: int, shapes: list[tuple[int, int]]):
        self.layers[L] = [torch.empty((n, *s), dtype=torch.uint8, device=self.device) for s in shapes]

    def put(self, L: int, i: int, parts: list[torch.Tensor]):
        for dst, src in zip(self.layers[L], parts, strict=True):
            dst[i].copy_(src.view(torch.uint8).view(dst.shape[1:]), non_blocking=False)

    def drop_layer(self, L: int):
        self.layers.pop(L, None)

    def expert(self, L, i):
        return tuple(t[i] for t in self.layers[L])

    def resident_bytes(self):
        return sum(t.numel() for ts in self.layers.values() for t in ts)


class HostExpertStore(ResidentExpertStore):
    """Packed experts in host RAM (pinned when possible) with a device-side LRU of packed experts: a miss copies
    one expert (18.8 MB) host -> device. Counters: hits, misses, bytes copied, seconds spent in copies."""

    def __init__(self, device, cache_bytes: int, pin: bool = True, policy: str = "lru"):
        super().__init__("cpu")
        self.dev = torch.device(device)
        self.cap = max(8, int(cache_bytes // EXPERT_BYTES))
        self.pin = pin
        # 'lru' evicts; 'static' keeps the first `cap` experts it sees (better when one decode step touches more
        # experts than fit: LRU over a cyclic layer-by-layer sweep then hits almost never)
        self.policy = policy
        self.cache: collections.OrderedDict = collections.OrderedDict()
        self.stats = {"hits": 0, "misses": 0, "h2d_bytes": 0, "h2d_s": 0.0}

    def allocate(self, L, n, shapes):
        def mk(s):
            t = torch.empty((n, *s), dtype=torch.uint8, device="cpu")
            if self.pin:
                try:
                    return t.pin_memory()
                except RuntimeError:
                    self.pin = False
            return t
        self.layers[L] = [mk(s) for s in shapes]

    def drop_layer(self, L):
        super().drop_layer(L)
        for k in [k for k in self.cache if k[0] == L]:
            del self.cache[k]

    def expert(self, L, i):
        key = (L, i)
        if key in self.cache:
            self.cache.move_to_end(key)
            self.stats["hits"] += 1
            return self.cache[key]
        t0 = time.time()
        out = tuple(t[i].to(self.dev, non_blocking=self.pin) for t in self.layers[L])
        self.stats["misses"] += 1
        self.stats["h2d_bytes"] += EXPERT_BYTES
        if self.policy == "lru" or len(self.cache) < self.cap:
            self.cache[key] = out
        while len(self.cache) > self.cap:
            self.cache.popitem(last=False)
        self.stats["h2d_s"] += time.time() - t0
        return out

    def device_bytes(self) -> int:
        return len(self.cache) * EXPERT_BYTES


def _majflt() -> int:
    try:
        with open("/proc/self/stat") as f:
            return int(f.read().rsplit(")", 1)[1].split()[9])
    except (OSError, IndexError, ValueError):
        return 0


_IO_ALIGN = 4096  # O_DIRECT alignment of buffer address, file offset and length (page / ext4 block)
_STAGE_CHUNK = 1 << 30  # pinned staging is allocated in pieces of at most this size (no power-of-2 round-up waste)


def _aligned_host(nbytes: int, pin: bool) -> tuple[torch.Tensor, bool]:
    """A uint8 host buffer of ``nbytes`` whose data pointer is ``_IO_ALIGN``-aligned; pinned when ``pin`` and
    possible. Returns (buffer, pinned)."""
    want = nbytes + _IO_ALIGN
    buf = None
    if pin:  # host memory always: this runs inside forward()'s device context
        try:
            buf = torch.empty(want, dtype=torch.uint8, device="cpu", pin_memory=True)
        except RuntimeError:
            pin = False
    if buf is None:
        buf = torch.empty(want, dtype=torch.uint8, device="cpu")
    off = (-buf.data_ptr()) % _IO_ALIGN
    return buf[off:off + nbytes], pin


def _pread_full(fd: int, mv: memoryview, off: int):
    """Read len(mv) bytes at file offset ``off`` into ``mv`` (no intermediate copy where os.preadv exists)."""
    done, n = 0, len(mv)
    while done < n:
        if hasattr(os, "preadv"):
            got = os.preadv(fd, [mv[done:]], off + done)
        else:
            b = os.pread(fd, n - done, off + done)
            got = len(b)
            mv[done:done + got] = b
        if got <= 0:
            raise EOFError(f"short read at offset {off + done} of fd {fd}")
        done += got


class _StageSlot:
    """One expert's worth of host staging: six part views, the pending read and the last device copy's event."""
    __slots__ = ("event", "future", "used", "views")

    def __init__(self, views):
        self.views, self.future, self.event, self.used = views, None, None, False

    def settle(self):
        """Wait until nothing reads into or copies out of this slot any more."""
        if self.future is not None:
            with contextlib.suppress(Exception):
                self.future.result()
            self.future = None
        if self.event is not None:
            self.event.synchronize()
            self.event = None


class DiskExpertStore(HostExpertStore):
    """Packed experts in per-layer files on local disk (one file per expert part, written through a memory map at
    load time). Device cache as in :class:`HostExpertStore`.

    Device-cache misses are served in one of two ways:
    * ``io_workers == 0``: the original path. ``t[i].to(device)`` on the memory map: the copy page-faults the
      expert in from disk, single-threaded and synchronous, staged through pageable memory.
    * ``io_workers > 0`` (default on a GPU): batched. When a layer's routing is known, :meth:`prefetch` starts reading every
      expert it will miss, concurrently (``io_workers`` threads, ``os.preadv`` on the part files, ``O_DIRECT`` if
      ``direct`` allows and the ranges are aligned), into pinned host staging slots. Each miss then waits only for
      its own read and is copied to the device asynchronously from pinned memory. A layer's staged experts stay
      in the slots until other layers need them, so the token chunks of a long prefill read each expert from disk
      once and only repeat the pinned host-to-device copy. The staging holds at most ``stage_bytes``; it grows
      only when a single layer needs more slots.
    Both paths move the same bytes, so outputs are identical; the device-cache state machine (hits, misses, the
    lru/static policy, eviction order) is the same call for call. ``io_workers=None`` picks 16 on a GPU and 0 on a
    CPU device, where the memory map is zero-copy and the batched path would add two host copies per expert.

    Counters: ``hits``, ``misses``, ``h2d_bytes`` (device-cache misses and the bytes copied for them), ``h2d_s``
    (seconds spent serving misses, read waits included), ``majflt`` (major page faults of this process, absolute)
    and, batched path only: ``disk_reads`` / ``disk_bytes`` (experts read from disk), ``disk_read_s`` (summed
    per-read seconds across threads), ``disk_wait_s`` (seconds the forward pass waited for reads),
    ``stage_hits`` (misses served from staging without a read), ``direct_reads`` (reads done with O_DIRECT)."""

    def __init__(self, device, cache_bytes: int, root: str, policy: str = "lru", io_workers: int | None = None,
                 direct: bool | str = "auto", stage_bytes: int = 3 << 30):
        super().__init__(device, cache_bytes, pin=False, policy=policy)
        self.root = root
        os.makedirs(root, exist_ok=True)
        self.files: dict[int, list] = {}
        self._gen = 0
        self.io_workers = (0 if self.dev.type == "cpu" else 16) if io_workers is None else io_workers
        self.direct = bool(direct) and hasattr(os, "O_DIRECT")  # "auto" == True: falls back per read if refused
        self.stage_bytes = stage_bytes
        self._pool: cf.ThreadPoolExecutor | None = None
        self._fds: dict[str, tuple[int, int]] = {}  # path -> (buffered fd, O_DIRECT fd or -1)
        self._stage: collections.OrderedDict = collections.OrderedDict()  # (L, i) -> _StageSlot, LRU order
        self._free: list[_StageSlot] = []
        self._n_slots = 0
        self._pin_stage = self.dev.type == "cuda"
        self._slot_parts: list[tuple[int, tuple[int, int]]] | None = None  # (aligned bytes, shape) per part
        self._stats_lock = threading.Lock()
        self.stats.update({"majflt": _majflt(), "disk_reads": 0, "disk_bytes": 0, "disk_read_s": 0.0,
                           "disk_wait_s": 0.0, "stage_hits": 0, "direct_reads": 0})

    def allocate(self, L, n, shapes):
        self._gen += 1
        self._unstage(L)
        parts, files = [], []
        for k, s in enumerate(shapes):
            path = os.path.join(self.root, f"L{L:02d}_p{k}_g{self._gen}.bin")
            mm = np.memmap(path, dtype=np.uint8, mode="w+", shape=(n, *s))
            parts.append(torch.from_numpy(mm))
            files.append((path, mm))
        self.layers[L] = parts
        self.files[L] = files

    def drop_layer(self, L):
        super().drop_layer(L)
        self._unstage(L)
        for path, _mm in self.files.pop(L, []):
            self._close_fd(path)
            with contextlib.suppress(OSError):
                os.remove(path)

    def close(self):
        for slot in list(self._stage.values()):
            slot.settle()
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None
        for path in list(self._fds):
            self._close_fd(path)

    def expert(self, L, i):
        if self.io_workers > 0:
            return self.experts(L, [i])[0]
        out = super().expert(L, i)
        self.stats["majflt"] = _majflt()
        return out

    # ------------------------------------------------------------ batched path
    def experts(self, L: int, ids: list[int]) -> list[tuple[torch.Tensor, ...]]:
        """``[self.expert(L, i) for i in ids]`` with the misses read concurrently (ids distinct)."""
        if self.io_workers <= 0:
            return [self.expert(L, i) for i in ids]
        out: list = [None] * len(ids)
        miss = []
        for j, i in enumerate(ids):  # HostExpertStore.expert's cache transitions, in the same order
            key = (L, i)
            if key in self.cache:
                self.cache.move_to_end(key)
                self.stats["hits"] += 1
                out[j] = self.cache[key]
                continue
            miss.append(j)
            self.stats["misses"] += 1
            self.stats["h2d_bytes"] += EXPERT_BYTES
            if self.policy == "lru" or len(self.cache) < self.cap:
                self.cache[key] = None  # filled below
            while len(self.cache) > self.cap:
                self.cache.popitem(last=False)
        if miss:
            t0 = time.time()
            try:
                self.prefetch(L, [ids[j] for j in miss], _skip_cached=False)
                for j in miss:
                    key = (L, ids[j])
                    out[j] = self._from_stage(L, ids[j])
                    if key in self.cache:
                        self.cache[key] = out[j]
            except BaseException:
                for key in [k for k, v in self.cache.items() if v is None]:
                    del self.cache[key]
                raise
            self.stats["h2d_s"] += time.time() - t0
        self.stats["majflt"] = _majflt()
        return out

    def prefetch(self, L: int, ids: Iterable[int], _skip_cached: bool = True):
        """Start reading experts of layer L that are neither on the device nor staged (no-op on the original
        path). Never evicts staged experts of layer L, so it stops early when the staging is full of them."""
        if self.io_workers <= 0 or L not in self.files:
            return
        for i in ids:
            key = (L, i)
            if key in self._stage or (_skip_cached and key in self.cache):
                continue
            slot = self._take_slot(L, evict_same_layer=False)
            if slot is None:
                return
            self._submit(slot, L, i)

    def _from_stage(self, L: int, i: int) -> tuple[torch.Tensor, ...]:
        key = (L, i)
        slot = self._stage.get(key)
        if slot is None:
            slot = self._take_slot(L, evict_same_layer=True)
            self._submit(slot, L, i)
        elif slot.used:
            self.stats["stage_hits"] += 1
        self._stage.move_to_end(key)
        if slot.future is not None:
            t0 = time.time()
            try:
                slot.future.result()
            except BaseException:
                del self._stage[key]
                slot.future = None
                self._free.append(slot)
                raise
            finally:
                self.stats["disk_wait_s"] += time.time() - t0
            slot.future = None
        slot.used = True
        if self.dev.type == "cpu":  # .to() would alias the slot, which a later read overwrites
            return tuple(v.clone() for v in slot.views)
        out = tuple(v.to(self.dev, non_blocking=self._pin_stage) for v in slot.views)
        if self.dev.type == "cuda":  # the slot is reused only after these copies are done (_StageSlot.settle)
            slot.event = torch.cuda.Event()
            slot.event.record()
        return out

    def _submit(self, slot: _StageSlot, L: int, i: int):
        jobs = []
        for k, (path, _mm) in enumerate(self.files[L]):
            part = self.layers[L][k]
            assert tuple(slot.views[k].shape) == tuple(part.shape[1:]), (slot.views[k].shape, part.shape)
            nb = slot.views[k].numel()
            jobs.append((self._fd(path), i * nb, nb, slot.views[k].view(-1)))
        slot.used = False
        self._stage[(L, i)] = slot
        if self._pool is None:
            self._pool = cf.ThreadPoolExecutor(self.io_workers, thread_name_prefix="expert-io")
        slot.future = self._pool.submit(self._read, jobs)
        self.stats["disk_reads"] += 1
        self.stats["disk_bytes"] += sum(j[2] for j in jobs)

    def _read(self, jobs):
        t0, n_direct = time.time(), 0
        for (fd_b, fd_d), off, nb, dst in jobs:
            mv = memoryview(dst.numpy())
            use_d = (self.direct and fd_d >= 0 and off % _IO_ALIGN == 0 and nb % _IO_ALIGN == 0
                     and dst.data_ptr() % _IO_ALIGN == 0)
            if use_d:
                try:
                    _pread_full(fd_d, mv, off)
                    n_direct += 1
                    continue
                except OSError as e:  # this file system refuses O_DIRECT reads: use the page cache from now on
                    if e.errno not in (errno.EINVAL, errno.EOPNOTSUPP):
                        raise
                    self.direct = False
            _pread_full(fd_b, mv, off)
        with self._stats_lock:
            self.stats["disk_read_s"] += time.time() - t0
            self.stats["direct_reads"] += n_direct

    def _fd(self, path: str) -> tuple[int, int]:
        fds = self._fds.get(path)
        if fds is None:
            fd_d = -1
            if self.direct:
                # write back what the load wrote through the map before reading around the page cache (the
                # kernel also does this for direct reads; done once per file)
                mm = next((m for fs in self.files.values() for p, m in fs if p == path), None)
                if mm is not None:
                    mm.flush()
                try:
                    fd_d = os.open(path, os.O_RDONLY | os.O_DIRECT)
                except OSError:
                    fd_d = -1
            fds = (os.open(path, os.O_RDONLY), fd_d)
            self._fds[path] = fds
        return fds

    def _close_fd(self, path: str):
        for fd in self._fds.pop(path, (-1, -1)):
            if fd >= 0:
                with contextlib.suppress(OSError):
                    os.close(fd)

    def _unstage(self, L: int):
        for key in [k for k in self._stage if k[0] == L]:
            slot = self._stage.pop(key)
            slot.settle()
            self._free.append(slot)

    def _take_slot(self, L: int, evict_same_layer: bool) -> _StageSlot | None:
        """A free staging slot: a never-used one, else the least recently used slot of another layer, else a new
        allocation (while under ``stage_bytes``), else (if allowed) the least recently used slot of layer L,
        preferring slots already consumed."""
        if not self._free:
            victim = next((k for k in self._stage if k[0] != L), None)
            if victim is None and not self._grow():
                if not evict_same_layer:
                    return None
                victim = next((k for k, s in self._stage.items() if s.used and s.future is None), None)
                if victim is None:
                    victim = next(iter(self._stage), None)
                if victim is None:
                    raise RuntimeError("expert staging has no slots")
            if victim is not None and not self._free:
                slot = self._stage.pop(victim)
                slot.settle()
                self._free.append(slot)
        return self._free.pop()

    def _grow(self) -> bool:
        if self._slot_parts is None:
            some = next(iter(self.layers.values()))
            self._slot_parts = [(-(-int(np.prod(t.shape[1:])) // _IO_ALIGN) * _IO_ALIGN, tuple(t.shape[1:]))
                                for t in some]
        stride = sum(nb for nb, _ in self._slot_parts)
        room = max(1, int(self.stage_bytes // stride)) - self._n_slots
        if room <= 0:
            return False
        n = max(1, min(room, 64, (_STAGE_CHUNK - _IO_ALIGN) // stride))
        buf, self._pin_stage = _aligned_host(n * stride, self._pin_stage)
        for s in range(n):
            views, off = [], s * stride
            for nb, shape in self._slot_parts:
                views.append(buf[off:off + int(np.prod(shape))].view(shape))
                off += nb
            self._free.append(_StageSlot(views))
        self._n_slots += n
        return True

    def stage_bytes_allocated(self) -> int:
        return self._n_slots * sum(nb for nb, _ in (self._slot_parts or []))

    def disk_bytes(self) -> int:
        return sum(os.path.getsize(p) for fs in self.files.values() for p, _ in fs if os.path.exists(p))


class ByteLRU:
    """Bounded LRU of raw byte ranges keyed by (shard, start, end); shared between arms on CPU tests."""

    def __init__(self, capacity_bytes: int):
        self.cap, self.size = capacity_bytes, 0
        self.d: collections.OrderedDict = collections.OrderedDict()
        self.hits = self.misses = 0
        self._lock = threading.Lock()

    def get(self, key, fetch: Callable[[], bytes]) -> bytes:
        with self._lock:
            if key in self.d:
                self.d.move_to_end(key)
                self.hits += 1
                return self.d[key]
            self.misses += 1
        b = fetch()
        with self._lock:
            if key not in self.d:
                self.d[key] = b
                self.size += len(b)
                while self.size > self.cap and len(self.d) > 1:
                    _, old = self.d.popitem(last=False)
                    self.size -= len(old)
        return b


class LazyExpertStore(ExpertStore):
    """Experts fetched from the Hub when first selected (CPU verification): each expert's six tensors are
    resolved to source byte ranges by ``ranges(L, i)`` and cached in a shared :class:`ByteLRU`."""

    def __init__(self, src: P.Source, ranges: Callable[[int, int], list[tuple[str, int, int, str, list]]],
                 cache: ByteLRU):
        self.src, self.ranges, self.cache = src, ranges, cache

    def expert(self, L, i):
        out = []
        for shard, a, b, dt, shape in self.ranges(L, i):
            raw = self.cache.get((shard, a, b), lambda s=shard, a=a, b=b: self.src.read(s, a, b))
            out.append(to_tensor(raw, dt, shape))
        return tuple(out)


class PackedMoE(nn.Module):
    """``MoE.forward`` (inference/model.py:L891-L906) over packed experts: route, then for each selected
    local expert in ascending id dequantise w1/w2/w3 (exact MXFP4 x E8M0 -> bf16) into the reference
    ``Expert`` module and accumulate in fp32, then add the shared expert. Ascending local id equals
    ascending original id (order-preserving renumbering), so the accumulation order of a pruned layer
    equals that of the masked full layer."""

    # grouped path only: dispatch at most this many tokens at a time (0 = all at once). The padded per-expert
    # blocks scale with the busiest expert's count, so a batched prefill (T4 run 2026-12-22: 8 prompts, ~1.7k
    # tokens) otherwise needs GiBs of transient memory. Decode steps (T = batch) are never split.
    token_chunk: int = 512

    def __init__(self, M, args, layer_id: int, gate_weight: torch.Tensor, gate_bias: torch.Tensor,
                 shared_experts: nn.Module, store: ExpertStore, allowed: torch.Tensor | None = None,
                 tiebreak: str = "stable", gate_gemm: str = "blas", expert_ids: list[int] | None = None,
                 group: int = 0):
        super().__init__()
        self.group = group  # 0: per-expert reference loop (exact order of ops); g > 0: g experts per dequant/bmm
        self.layer_id, self.dim = layer_id, args.dim
        self.n_experts, self.topk = gate_weight.shape[0], args.n_activated_experts
        self.route_scale, self.norm_topk_prob, self.gate_temp = args.route_scale, args.norm_topk_prob, args.gate_temp
        assert args.score_func == "sqrtsoftplus", args.score_func
        self.gate_w = gate_weight.detach().float()  # plain tensors (not Parameters): swap_keep replaces them
        self.gate_b = gate_bias.detach().float()
        self.allowed = allowed
        self.shared_experts = shared_experts
        self.store, self.tiebreak, self.gate_gemm = store, tiebreak, gate_gemm
        self.expert_ids = expert_ids  # local -> original id (for recording); None = identity
        with torch.device("meta"):
            self._ex = M.Expert(args.dim, args.moe_inter_dim, dtype=torch.float4_e2m1fn_x2,
                                swiglu_limit=args.swiglu_limit)
        self.record: list | None = None
        self.timing = {"dequant_s": 0.0, "experts": 0}

    def _grouped(self, *a):
        return _grouped_impl(self, *a)

    def _set_expert(self, packed):
        w1, s1, w2, s2, w3, s3 = packed
        for lin, w, s in ((self._ex.w1, w1, s1), (self._ex.w2, w2, s2), (self._ex.w3, w3, s3)):
            p = nn.Parameter(deq_fp4(w, s), requires_grad=False)
            p.qkind = "fp4"
            lin.weight = p
            lin.scale = None
        return self._ex

    def forward(self, x: torch.Tensor, image_mask=None) -> torch.Tensor:
        shape = x.size()
        x = x.view(-1, self.dim)
        weights, indices = route(x, self.gate_w, self.gate_b, self.topk, self.route_scale, self.norm_topk_prob,
                                 self.gate_temp, self.allowed, self.tiebreak, self.gate_gemm)
        if self.record is not None:
            ids = indices if self.expert_ids is None else torch.as_tensor(self.expert_ids, device=indices.device)[indices]
            self.record.append((ids.cpu(), weights.float().cpu()))
        y = torch.zeros_like(x, dtype=torch.float32)
        counts = torch.bincount(indices.flatten(), minlength=self.n_experts).tolist()
        prefetch = getattr(self.store, "prefetch", None)
        if prefetch is not None:  # start reading this layer's experts (all token chunks) before the first is used
            prefetch(self.layer_id, [i for i, c in enumerate(counts) if c])
        if self.group:
            T = x.size(0)
            ch = self.token_chunk if 0 < self.token_chunk < T else T
            for c0 in range(0, T, ch):
                ii = indices[c0:c0 + ch]
                cc = counts if ch == T else torch.bincount(ii.flatten(), minlength=self.n_experts).tolist()
                self._grouped(x[c0:c0 + ch], weights[c0:c0 + ch], ii, [i for i, c in enumerate(cc) if c], cc,
                              y[c0:c0 + ch])
            y += self.shared_experts(x)
            return y.type_as(x).view(shape)
        for i in [i for i, c in enumerate(counts) if c]:
            ex = self._set_expert(self.store.expert(self.layer_id, i))
            idx, top = torch.where(indices == i)
            y[idx] += ex(x[idx], weights[idx, top, None])
            self.timing["experts"] += 1
        y += self.shared_experts(x)
        return y.type_as(x).view(shape)


def _act_q(x: torch.Tensor) -> torch.Tensor:
    """The activation side of qlinear: FP8 per-32 quantise-dequantise, bf16 out (row-chunked, same bits)."""
    return fp8_qdq_bf16(x)


def _deq_stack(w: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    g, o = w.shape[:2]
    return deq_fp4(w.reshape(g * o, -1), s.reshape(g * o, -1)).view(g, o, -1)


def _grouped_impl(self, x, weights, indices, uniq, counts, y):
    """Vectorised MoE dispatch, ``self.group`` experts per dequantisation/bmm.

    (token, slot) pairs are sorted by expert id; one index_put builds per-expert row blocks padded to the largest
    count; each group of experts is dequantised as one stacked tensor and run as three bmm's; contributions are
    gathered back to [token, slot] and added per token in ascending expert id (the reference MoE.forward order,
    inference/model.py:L897-L902). Same math as the per-expert loop (FP8 activation quantisation per row, bf16
    GEMMs, fp32 accumulation); GEMM shapes differ, so not bit-identical to it. The number of kernel launches no
    longer grows with the number of distinct experts, only with the number of groups."""
    T, k = indices.shape
    dev = x.device
    lim = self._ex.swiglu_limit
    flat_e = indices.reshape(-1)
    key = flat_e * T + torch.arange(T, device=dev).repeat_interleave(k)
    order = torch.argsort(key)  # unique keys: a token never routes twice to one expert
    e_s = flat_e[order]
    t_s = order // k
    uniq_t = torch.tensor(uniq, device=dev)
    cnt = torch.tensor([counts[i] for i in uniq], device=dev)
    starts = torch.cumsum(cnt, 0) - cnt
    u_of_e = torch.zeros(self.n_experts, dtype=torch.long, device=dev)
    u_of_e[uniq_t] = torch.arange(len(uniq), device=dev)
    u_s = u_of_e[e_s]
    pos_s = torch.arange(T * k, device=dev) - starts[u_s]
    mc = max(counts[i] for i in uniq)
    X = x.new_zeros(len(uniq), mc, self.dim)
    X[u_s, pos_s] = x[t_s]
    Wt = torch.zeros(len(uniq), mc, 1, dtype=torch.float32, device=dev)
    Wt[u_s, pos_s, 0] = weights.reshape(-1)[order].float()
    out = torch.empty(len(uniq), mc, self.dim, dtype=x.dtype, device=dev)
    for g0 in range(0, len(uniq), self.group):
        g1 = min(len(uniq), g0 + self.group)
        w1p, s1p, w2p, s2p, w3p, s3p = _experts_stacked(self.store, self.layer_id, uniq[g0:g1])
        w1, w3 = _deq_stack(w1p, s1p), _deq_stack(w3p, s3p)
        xg = _act_q(X[g0:g1])  # per group: row-wise op, same bits as quantising all of X at once, 1/groups the memory
        gate = torch.bmm(xg, w1.transpose(1, 2)).float()
        up = torch.bmm(xg, w3.transpose(1, 2)).float()
        del w1, w3
        if lim > 0:
            up = up.clamp(-lim, lim)
            gate = gate.clamp(max=lim)
        h = (Wt[g0:g1] * (F.silu(gate) * up)).to(x.dtype)
        w2 = _deq_stack(w2p, s2p)
        out[g0:g1] = torch.bmm(_act_q(h), w2.transpose(1, 2))
        del w2
    contrib = torch.empty(T * k, self.dim, dtype=x.dtype, device=dev)
    contrib[order] = out[u_s, pos_s]
    contrib = contrib.view(T, k, self.dim)
    slot_order = torch.argsort(indices, dim=1)  # ascending expert id within each token
    contrib = contrib.gather(1, slot_order.unsqueeze(-1).expand(-1, -1, self.dim))
    for j in range(k):
        y += contrib[:, j]
    self.timing["experts"] += len(uniq)


# ============================================================================ Engram rows on demand


class EngramRowCache:
    """Engram table rows fetched by HTTP range when a step needs them, held in an LRU.

    A FUNCTIONAL-TESTING WORKAROUND: every decode step that misses pays network latency. Counters:
    lookups / hits / misses / rows fetched, plus network bytes, requests and seconds (reader category
    ``engram``) and the time the forward pass actually waited (``stall_s``)."""

    def __init__(self, reader: RangeReader, src: P.Source, layer_ids: Iterable[int], capacity_rows: int = 1 << 20,
                 workers: int = 128, scales_local: bool = False, chunk: int = 16 << 20):
        self.reader, self.capacity = reader, capacity_rows
        self.meta = {}
        for L in layer_ids:
            m = {}
            for part in ("weight", "scale"):
                name = f"layers.{L}.engram.embed.{part}"
                shard = src.weight_map()[name]
                base, h, _ = src.header(shard)
                a, _b = h[name]["data_offsets"]
                m[part] = (shard, base + a, int(h[name]["shape"][1]))
            self.meta[L] = m
        self.lru: collections.OrderedDict = collections.OrderedDict()
        self.pool = cf.ThreadPoolExecutor(4)  # per-layer coordinators
        self.warm_pool = cf.ThreadPoolExecutor(2)
        self._warming: list[cf.Future] = []
        self.fetch_pool = cf.ThreadPoolExecutor(workers)  # individual range requests
        self.pending: dict[int, cf.Future] = {}
        self.stats = {"lookups": 0, "unique": 0, "hits": 0, "misses": 0, "stall_s": 0.0, "fetch_wall_s": 0.0}
        self._lock = threading.Lock()
        # optional: the whole E8M0 scale table of each layer in host RAM (rows x 8 B; 3.07 GB per layer at 1214
        # size), so a miss costs one range request (the row) instead of two
        self.scales: dict[int, torch.Tensor] = {}
        if scales_local:
            for L in self.meta:
                shard, off, w = self.meta[L]["scale"]
                name = f"layers.{L}.engram.embed.scale"
                rows = int(src.header(shard)[1][name]["shape"][0])
                buf = torch.empty(rows * w, dtype=torch.uint8, device="cpu")
                n = rows * w

                def one(a, shard=shard, off=off, buf=buf, n=n):
                    b = min(n, a + chunk)
                    buf[a:b] = torch.frombuffer(bytearray(self.reader.get(shard, off + a, off + b, "engram_scales")),
                                                dtype=torch.uint8)

                list(self.fetch_pool.map(one, range(0, n, chunk)))
                self.scales[L] = buf.view(rows, w)

    def _get(self, L: int, part: str, r: int) -> bytes:
        shard, off, w = self.meta[L][part]
        return self.reader.get(shard, off + r * w, off + (r + 1) * w, "engram")

    def _fetch(self, L: int, rows: list[int]):
        """Row and scale of every missing row as independent parallel requests (one round trip when the pool is
        wide enough)."""
        t0 = time.time()
        parts = ("weight",) if L in self.scales else ("weight", "scale")
        jobs = [(part, r) for r in rows for part in parts]
        got = dict(zip(jobs, self.fetch_pool.map(lambda j: self._get(L, j[0], j[1]), jobs), strict=True))
        with self._lock:
            for r in rows:
                self.lru[(L, r)] = (got[("weight", r)], got.get(("scale", r)))
        with self._lock:
            while len(self.lru) > self.capacity:
                self.lru.popitem(last=False)
            self.stats["fetch_wall_s"] += time.time() - t0

    def warm(self, L: int, ids: np.ndarray):
        """Fetch rows known in advance (e.g. every prompt's prefill rows, while weights load) in the background.
        Counted separately (``warm_rows``, ``warm_wall_s``), not as lookups; the first prefetch waits for them."""
        uniq = np.unique(ids.reshape(-1)).tolist()
        with self._lock:
            miss = [r for r in uniq if (L, r) not in self.lru]
        self.stats["warm_rows"] = self.stats.get("warm_rows", 0) + len(miss)
        t0 = time.time()

        def job():
            self._fetch(L, miss)
            with self._lock:
                self.stats["warm_wall_s"] = max(self.stats.get("warm_wall_s", 0.0), time.time() - t0)
        if miss:
            self._warming.append(self.warm_pool.submit(job))

    def wait_warm(self):
        if self._warming:
            t0 = time.time()
            for f in self._warming:
                f.result()
            self._warming.clear()
            self.stats["warm_wait_s"] = self.stats.get("warm_wait_s", 0.0) + time.time() - t0

    def prefetch(self, L: int, ids: np.ndarray):
        """Start fetching the rows of ``ids`` not cached (background); counts hits and misses."""
        self.wait_warm()
        uniq = np.unique(ids.reshape(-1)).tolist()
        with self._lock:
            miss = [r for r in uniq if (L, r) not in self.lru]
            self.stats["lookups"] += int(ids.size)
            self.stats["unique"] += len(uniq)
            self.stats["misses"] += len(miss)
            self.stats["hits"] += len(uniq) - len(miss)
        prev = self.pending.get(L)
        if prev is not None:
            prev.result()
        self.pending[L] = self.pool.submit(self._fetch, L, miss) if miss else None

    def gather(self, L: int, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        fut = self.pending.pop(L, None)
        if fut is not None:
            t0 = time.time()
            fut.result()
            self.stats["stall_s"] += time.time() - t0
        flat = ids.reshape(-1).tolist()
        with self._lock:
            missing = [r for r in set(flat) if (L, r) not in self.lru]
        if missing:  # not prefetched (or evicted): fetch synchronously
            t0 = time.time()
            self._fetch(L, sorted(missing))
            self.stats["stall_s"] += time.time() - t0
        with self._lock:
            rows = [self.lru[(L, r)] for r in flat]
            for r in set(flat):
                self.lru.move_to_end((L, r))
        w = torch.frombuffer(bytearray(b"".join(x[0] for x in rows)), dtype=torch.uint8).view(len(flat), -1)
        if L in self.scales:
            # explicit device: forward() runs this under `with torch.device(rt.device)`, which would otherwise
            # put the index on the GPU while the scale table lives in host RAM
            return w, self.scales[L][torch.tensor(flat, dtype=torch.long, device=self.scales[L].device)]
        s = torch.frombuffer(bytearray(b"".join(x[1] for x in rows)), dtype=torch.uint8).view(len(flat), -1)
        return w, s


class EngramRowsEmbedding(nn.Module):
    """Stands in for ``ParallelEngramEmbedding`` (inference/model.py:L296-L325, world_size 1): the same
    FP8 x E8M0 dequantisation, rows from :class:`EngramRowCache`."""

    def __init__(self, cache: EngramRowCache, layer_id: int, device, block: int = 32):
        super().__init__()
        self.cache, self.layer_id, self.device, self.block = cache, layer_id, torch.device(device), block

    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        w, s = self.cache.gather(self.layer_id, indices.cpu())
        w, s = w.to(self.device), s.to(self.device)
        values = w.view(torch.float8_e4m3fn).float().unflatten(-1, (-1, self.block)) * e8m0_to_f32(s).unsqueeze(-1)
        return values.flatten(-2).to(torch.bfloat16).view(*indices.shape, -1)


# ============================================================================ the runtime


class _DraftHead:
    """The shared LM head as ``DSparkBlock.forward_head`` calls it: ``head(x, full_logits=True)`` (ParallelHead,
    inference/model.py:L999-L1019), through the runtime's chunked bf16-upcast head."""

    def __init__(self, rt: V41Runtime):
        self.rt = rt

    def __call__(self, x: torch.Tensor, full_logits: bool = False) -> torch.Tensor:
        return self.rt.head_logits(x if full_logits else x[:, -1])


class _Embed(nn.Module):
    """Token embedding, either resident or row-by-row from the Hub (CPU tests)."""

    def __init__(self, weight: torch.Tensor | None, row_fetch: Callable[[list[int]], torch.Tensor] | None,
                 out_device=None):
        super().__init__()
        self.weight, self.row_fetch, self.out_device = weight, row_fetch, out_device

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        if self.weight is not None:
            out = F.embedding(ids.to(self.weight.device), self.weight)
            return out if self.out_device is None else out.to(self.out_device)
        rows = self.row_fetch(ids.reshape(-1).tolist())
        return rows.view(*ids.shape, -1)


class V41Runtime:
    """DeepSeek-V4.1 text model with incremental decoding (batch 1 by default).

    ``keep``: a :class:`~edgecoder.flagship.prune_checkpoint.KeepSpec` (physically pruned: weights come from the
    builder plan, gate rows sliced, experts renumbered) or None (native checkpoint names). ``mask``: optional
    {layer: bool[384]} for the masked-native arm (keep=None). ``layers``: subset of backbone layer ids to run
    (reduced-layer verification; every consumer must follow its KV/index source), default all.
    ``disk_io_workers`` / ``disk_direct`` / ``disk_stage_bytes``: the disk tier's batched reads (see
    :class:`DiskExpertStore`; ``disk_io_workers=0`` restores the memory-map fault path)."""

    def __init__(self, ref_dir: str, tokenizer, src: P.Source, reader: RangeReader, *, keep: P.KeepSpec | None = None,
                 mask: dict[int, torch.Tensor] | None = None, layers: list[int] | None = None, device="cpu",
                 max_seq_len: int = 4096, max_batch: int = 1, expert_mode: str = "resident",
                 embed_mode: str = "resident", gate_gemm: str = "blas", tiebreak: str = "stable",
                 engram_cache: EngramRowCache | None = None, byte_cache: ByteLRU | None = None,
                 share_spine_with: V41Runtime | None = None, load_workers: int = 32, log=print,
                 host_cache_bytes: int = 8 << 30, expert_group: int = 0, engram_scales_local: bool = False,
                 fuse_hc: bool = False, fuse_deq: bool = False, engram_workers: int = 128,
                 warm_prompts: list[list[int]] | None = None, spine_fp8: bool = False,
                 disk_dir: str | None = None, cache_policy: str = "lru", coalesce_bytes: int | None = None,
                 disk_io_workers: int | None = None, disk_direct: bool | str = "auto", disk_stage_bytes: int = 3 << 30):
        self.M, self.E = load_reference(ref_dir) if "model" not in sys.modules or not hasattr(
            sys.modules.get("model"), "Block") else (sys.modules["model"], sys.modules["engram"])
        self.device = torch.device(device)
        self.src, self.reader, self.log = src, reader, log
        self.keep, self.mask, self.gate_gemm, self.tiebreak = keep, mask, gate_gemm, tiebreak
        self.load_workers = load_workers
        # expert loads: adjacent byte ranges of one shard are merged into requests of at most this size (default
        # the source's chunk, so HubSource does not split them again; 0 = one request per tensor)
        self.coalesce_bytes = int(getattr(src, "chunk", 64 << 20) if coalesce_bytes is None else coalesce_bytes)
        self.spine_fp8 = spine_fp8
        self.bp = None
        if keep is not None:
            self.bp = P.plan(src, keep, P.BuildOptions(drop_vision=True), config=src.read_json("config.json"))
            cfg = P.pruned_configs(self.bp, src)["inference/config.json"]
        else:
            with open(os.path.join(ref_dir, "inference", "config.json")) as fh:
                cfg = json.load(fh)
        if fuse_hc:
            enable_fused_hc(self.M)
        if fuse_deq:
            enable_fused_deq()
        torch.set_default_dtype(BF16)
        self.args = make_args(self.M, cfg, max_seq_len, max_batch)
        a = self.args
        self.layers = list(range(a.n_layers)) if layers is None else sorted(layers)
        self.layout = self.E.EngramLayout.from_args(a)
        with torch.device("cpu"):
            self.hasher = self.E.NgramHashState(a, self.layout, tokenizer)
        eng_layers = [L for L in self.layers if L in a.engram_layer_ids]
        self.engram = engram_cache or (EngramRowCache(reader, src, eng_layers, scales_local=engram_scales_local,
                                                       workers=engram_workers)
                                       if eng_layers else None)
        self.expert_group = expert_group
        self.byte_cache = byte_cache
        self.expert_mode = expert_mode
        if expert_mode == "resident":
            self.store: ExpertStore = ResidentExpertStore(self.device)
        elif expert_mode == "host":  # packed experts in host RAM, device LRU of host_cache_bytes
            self.store = HostExpertStore(self.device, host_cache_bytes, policy=cache_policy)
        elif expert_mode == "disk":  # packed experts in memory-mapped files on local disk, device cache
            self.store = DiskExpertStore(self.device, host_cache_bytes, disk_dir or "/content/experts",
                                         policy=cache_policy, io_workers=disk_io_workers, direct=disk_direct,
                                         stage_bytes=disk_stage_bytes)
        else:
            self.store = LazyExpertStore(src, self._expert_ranges, byte_cache or ByteLRU(2 << 30))
        self.blocks: dict[int, nn.Module] = {}
        self.capture_dspark = False
        self.main_hidden: torch.Tensor | None = None
        self.mtp: list[nn.Module] = []  # DSpark stages, built by load_dspark()
        self.load_stats = {"spine_s": 0.0, "experts_s": 0.0, "spine_bytes_fetched": 0, "expert_bytes_fetched": 0}
        self._freqs: dict = {}
        self._share = share_spine_with
        self._load_global(embed_mode)
        # prompts known in advance: their prefill Engram rows are fetched in the background while weights load
        warm = [self.hasher(torch.tensor([p]), 0, None) for p in (warm_prompts or [])] if self.engram else []
        for L in self.layers:
            self._load_layer(L)
            blk_eng = getattr(self.blocks[L], "engram", None)
            if warm and blk_eng is not None:
                hi = blk_eng.layer_hash_index
                self.engram.warm(L, np.concatenate([h[:, :, hi, :].reshape(-1).numpy() for h in warm]))

    # ---------------------------------------------------------------- name resolution and fetching
    def _ckpt_meta(self, name: str):
        """(dtype, shape, kind) of a checkpoint tensor in this arm's view (pruned plan or native)."""
        if self.bp is not None:
            t = self.bp.tensor(name)
            return t.dtype, t.shape
        shard = self.src.weight_map()[name]
        _, h, _ = self.src.header(shard)
        return h[name]["dtype"], h[name]["shape"]

    def has(self, name: str) -> bool:
        if self.bp is not None:
            return name in self.bp.weight_map()
        return name in self.src.weight_map()

    def _read(self, name: str) -> torch.Tensor:
        if self.bp is not None:
            t = self.bp.tensor(name)
            raw = P.tensor_bytes(t, self.src)
            assert len(raw) == t.nbytes, name
            return to_tensor(raw, t.dtype, t.shape)
        shard = self.src.weight_map()[name]
        base, h, _ = self.src.header(shard)
        a, b = h[name]["data_offsets"]
        return to_tensor(self.src.read(shard, base + a, base + b), h[name]["dtype"], h[name]["shape"])

    def fetch(self, names: list[str]) -> dict[str, torch.Tensor]:
        with cf.ThreadPoolExecutor(min(self.load_workers, max(1, len(names)))) as ex:
            return dict(zip(names, ex.map(self._read, names), strict=True))

    def _prefix(self, L: int) -> str:
        """Checkpoint prefix of block L: backbone ``layers.L``; DSpark stage s is block ``n_layers + s`` (as in the
        reference, inference/model.py:L1210-L1216) stored under ``mtp.s``."""
        n = self.args.n_layers
        return f"mtp.{L - n}" if n <= L else f"layers.{L}"

    def _expert_names(self, L: int, i: int) -> list[str]:
        return [f"{self._prefix(L)}.ffn.experts.{i}.{w}.{k}" for w in EXPERT_PARTS for k in ("weight", "scale")]

    def _expert_ranges(self, L: int, i: int):
        out = []
        for n in self._expert_names(L, i):
            if self.bp is not None:
                t = self.bp.tensor(n)
                # backbone experts are planned from the KeepSpec; unpruned DSpark experts are plain copies
                assert t.kind == "expert" or (t.kind == "copy" and n.startswith("mtp.")), (n, t.kind)
                out.append((t.src_shard, t.src_start, t.src_end, t.dtype, t.shape))
            else:
                shard = self.src.weight_map()[n]
                base, h, _ = self.src.header(shard)
                a, b = h[n]["data_offsets"]
                out.append((shard, base + a, base + b, h[n]["dtype"], h[n]["shape"]))
        return out

    def _coalesced_runs(self, L: int, ids: list[int]) -> list[list]:
        """Layer L's expert tensors for local ids ``ids`` as merged byte ranges [shard, start, end, [(id, part, a, b)]]:
        ranges adjacent in a shard (an expert's three weights, its three scales, neighbouring kept experts) share a
        request of at most ``coalesce_bytes``. The bytes are identical to one read per tensor."""
        segs = sorted((shard, a, b, i, k) for i in ids for k, (shard, a, b, _dt, _shape)
                      in enumerate(self._expert_ranges(L, i)))
        runs: list[list] = []
        for shard, a, b, i, k in segs:
            r = runs[-1] if runs else None
            if r is not None and r[0] == shard and r[2] == a and b - r[1] <= self.coalesce_bytes:
                r[2] = b
                r[3].append((i, k, a, b))
            else:
                runs.append([shard, a, b, [(i, k, a, b)]])
        return runs

    # ---------------------------------------------------------------- loading
    def _load_global(self, embed_mode: str):
        t0 = time.time()
        b0 = self.reader.snapshot().get("weights", {}).get("bytes", 0)
        if self._share is not None:
            self.embed, self.norm, self.head_w = self._share.embed, self._share.norm, self._share.head_w
            return
        d = self.fetch(["norm.weight", "head.weight"])
        with torch.device("meta"):
            self.norm = self.M.RMSNorm(self.args.dim, self.args.norm_eps)
        self.norm.weight = nn.Parameter(d["norm.weight"].to(self.device, BF16), requires_grad=False)
        self.head_w = d["head.weight"].to(self.device, BF16)
        del d
        if embed_mode == "resident":
            self.embed = _Embed(self._read("embed.weight").to(self.device, BF16), None)
        elif embed_mode == "host":  # table in host RAM, rows gathered on the CPU (small GPUs)
            self.embed = _Embed(self._read("embed.weight").to("cpu", BF16), None, out_device=self.device)
        else:
            dt, shape = self._ckpt_meta("embed.weight")
            shard = self.src.weight_map()["embed.weight"]
            base, h, _ = self.src.header(shard)
            off = base + h["embed.weight"]["data_offsets"][0]
            rb = shape[1] * 2
            cache: dict[int, torch.Tensor] = {}

            def rows(ids, shard=shard, off=off, rb=rb, cache=cache):
                for r in set(ids) - set(cache):
                    cache[r] = to_tensor(self.src.read(shard, off + r * rb, off + (r + 1) * rb), dt, [shape[1]])
                return torch.stack([cache[r] for r in ids]).to(self.device)

            self.embed = _Embed(None, rows)
        self.load_stats["spine_s"] += time.time() - t0
        self.load_stats["spine_bytes_fetched"] += self.reader.snapshot().get("weights", {}).get("bytes", 0) - b0

    def _freqs_cis(self, compressed: bool) -> torch.Tensor:
        a = self.args
        if compressed not in self._freqs:
            osl, theta = (a.original_seq_len, a.compress_rope_theta) if compressed else (0, a.rope_theta)
            with torch.device("cpu"):
                f = self.M.precompute_freqs_cis.__wrapped__(a.rope_head_dim, a.max_seq_len, osl, theta, a.rope_factor,
                                                            a.beta_fast, a.beta_slow)
            self._freqs[compressed] = f.to(self.device)
        return self._freqs[compressed]

    def _materialize(self, root: nn.Module, data: dict, prefix: str):
        M, dev = self.M, self.device
        for mname, mod in root.named_modules():
            if ".experts." in mname + "." or "engram.embed" in mname:
                continue
            for pname, p in list(mod.named_parameters(recurse=False)):
                if pname == "scale" and isinstance(mod, M.Linear):
                    continue  # consumed with its weight
                full = f"{mname}.{pname}" if mname else pname
                ckn = prefix + full
                t = data[ckn].to(dev)
                if isinstance(mod, M.Linear) and pname == "weight":
                    kind = None
                    sc = data.get(ckn[:-len("weight")] + "scale")
                    if p.dtype == torch.float8_e4m3fn and self.spine_fp8:
                        newp = nn.Parameter(t.view(torch.float8_e4m3fn), requires_grad=False)
                        newp.qkind, newp.packed_scale = "fp8", sc.to(dev).view(torch.uint8)
                        mod.weight = newp
                        if getattr(mod, "scale", None) is not None:
                            mod.scale = None
                        continue
                    if p.dtype == torch.float8_e4m3fn:
                        t, kind = deq_fp8(t, sc.to(dev)), "fp8"
                    elif p.dtype == torch.float4_e2m1fn_x2:
                        t, kind = deq_fp4(t, sc.to(dev)), "fp4"
                    elif sc is not None:  # wo_a: FP8 stored, bf16 in the model (convert.py dequantises it)
                        t = deq_fp8(t, sc.to(dev))
                    newp = nn.Parameter(t.to(BF16 if kind else p.dtype), requires_grad=False)
                    newp.qkind = kind
                    mod.weight = newp
                    if getattr(mod, "scale", None) is not None:
                        mod.scale = None
                else:
                    assert tuple(t.shape) == tuple(p.shape), (ckn, t.shape, p.shape)
                    setattr(mod, pname, nn.Parameter(t.to(p.dtype), requires_grad=False))

    def _load_layer(self, L: int):
        M, a, dev = self.M, self.args, self.device
        t0 = time.time()
        b0 = self.reader.snapshot().get("weights", {}).get("bytes", 0)
        with torch.device("meta"):
            blk = M.Block(L, a, self.layout)
        blk.ffn.experts = nn.ModuleList()
        names = [n for n, _ in blk.named_parameters() if "engram.embed." not in n]
        want = [f"layers.{L}.{n}" for n in names if self.has(f"layers.{L}.{n}")]
        for c in list(want):
            if c.endswith(".weight") and self.has(c[:-6] + "scale") and c[:-6] + "scale" not in want:
                want.append(c[:-6] + "scale")
        sh = self._share.blocks.get(L) if self._share is not None else None
        data = self.fetch(want)
        self._materialize(blk, data, prefix=f"layers.{L}.")
        del data
        if sh is not None:  # alias byte-identical spine params to the other arm's (memory); gate is per-arm
            other = dict(sh.named_parameters())
            for name, p in list(blk.named_parameters()):
                q = other.get(name)
                if q is not None and q.shape == p.shape and q.dtype == p.dtype and torch.equal(q, p):
                    mod = blk.get_submodule(name.rsplit(".", 1)[0]) if "." in name else blk
                    setattr(mod, name.rsplit(".", 1)[-1], q)
        at = blk.attn
        ratio = at.compress_ratio
        at.freqs_cis = self._freqs_cis(bool(ratio))
        at.window_kv_cache = torch.zeros(a.max_batch_size, a.window_size, a.head_dim, device=dev)
        if at.is_kv_source:
            at.compress_kv_cache = torch.zeros(a.max_batch_size, a.max_seq_len // ratio, a.head_dim, device=dev)
            if at.compressor.compress_ratio > 1:
                shp = (a.max_batch_size, ratio, a.head_dim)
                at.compressor.kv_state = torch.zeros(shp, dtype=F32, device=dev)
                at.compressor.score_state = torch.full(shp, -torch.inf, dtype=F32, device=dev)
        if at.indexer is not None and at.indexer.owns_k:
            at.indexer.k_cache = torch.zeros(a.max_batch_size, a.max_seq_len // ratio, a.index_head_dim, device=dev)
        if blk.engram is not None:
            blk.engram.embed = EngramRowsEmbedding(self.engram, L, dev)
        at.register_forward_pre_hook(_attn_ctx_hook)
        n_exp = blk.ffn.gate.weight.shape[0]
        allowed = None if self.mask is None else self.mask[L].to(dev)
        kept_ids = list(self.keep.keep[f"layers.{L}"]) if self.keep is not None else None
        moe = PackedMoE(M, a, L, blk.ffn.gate.weight, blk.ffn.gate.bias, blk.ffn.shared_experts, self.store,
                        allowed=allowed, tiebreak=self.tiebreak, gate_gemm=self.gate_gemm, expert_ids=kept_ids,
                        group=self.expert_group)
        blk.ffn = moe
        left = [n for n, t in list(blk.named_parameters()) + list(blk.named_buffers()) if t.is_meta and "_ex." not in n]
        assert not left, left
        self.blocks[L] = blk
        self.load_stats["spine_s"] += time.time() - t0
        self.load_stats["spine_bytes_fetched"] += self.reader.snapshot().get("weights", {}).get("bytes", 0) - b0
        if isinstance(self.store, ResidentExpertStore):
            self._load_experts(L, n_exp)

    def _load_experts(self, L: int, n: int, reuse: dict[int, tuple] | None = None):
        """Fetch layer L's kept experts into the resident packed store (parallel range reads). ``reuse``:
        {local id: packed tensors already on the device} (e.g. a nested smaller expert-subset)."""
        t0 = time.time()
        b0 = self.reader.snapshot().get("weights", {}).get("bytes", 0)
        shapes = [(int(s[4][0]), int(np.prod(s[4][1:]))) for s in self._expert_ranges(L, 0)]
        self.store.allocate(L, n, shapes)
        reuse = reuse or {}
        for i, parts in reuse.items():
            self.store.put(L, i, list(parts))
        runs = self._coalesced_runs(L, [i for i in range(n) if i not in reuse])

        def one(run):
            shard, a, b, segs = run
            raw = self.src.read(shard, a, b)
            if len(raw) != b - a:
                raise OSError(f"short read {shard} [{a}, {b}): {len(raw)} B")
            return [(i, k, raw[s - a:e - a]) for i, k, s, e in segs]

        pending: dict[int, dict[int, torch.Tensor]] = {}
        with cf.ThreadPoolExecutor(self.load_workers) as ex:
            for got in ex.map(one, runs):
                for i, k, data in got:
                    pending.setdefault(i, {})[k] = torch.frombuffer(bytearray(data), dtype=torch.uint8).view(
                        shapes[k][0], -1)
                    if len(pending[i]) == len(shapes):
                        got_i = pending.pop(i)
                        self.store.put(L, i, [got_i[j] for j in range(len(shapes))])
        assert not pending, sorted(pending)
        self.load_stats["expert_requests"] = self.load_stats.get("expert_requests", 0) + len(runs)
        self.load_stats["experts_s"] += time.time() - t0
        self.load_stats["expert_bytes_fetched"] += self.reader.snapshot().get("weights", {}).get("bytes", 0) - b0

    # ---------------------------------------------------------------- DSpark draft head (mtp.*)
    def load_dspark(self):
        """Build the DSpark draft head as the reference does (Transformer.__init__, inference/model.py:L1210-L1216):
        reference ``DSparkBlock`` stages ``mtp.0 .. mtp.{S-1}`` (window-only attention, hc mixing, stage 0's
        main_proj / main_norm, the last stage's norm, Markov and confidence heads), each with its own routed experts
        (128, top-3 at 1214; ``get_moe_config``, L142-L149) in a :class:`PackedMoE` over the same expert store under
        block id ``n_layers + s``. Embedding and LM head are shared with the backbone. Drafting is greedy:
        temperature 0 makes the reference ``sample()`` an argmax (L1288-L1291). Turns on the capture of the target
        layers' block inputs (``main_hidden``, L1265-L1269)."""
        import dataclasses
        a = self.args
        assert a.dspark_block_size and a.n_mtp_layers, "this checkpoint has no DSpark draft head"
        self.dspark_args = dataclasses.replace(a, temperature=0.0)
        self.mtp = [self._load_dspark_stage(s) for s in range(a.n_mtp_layers)]
        self.capture_dspark = True

    def _load_dspark_stage(self, s: int):
        import dataclasses
        M, a, dev = self.M, self.dspark_args, self.device
        L = a.n_layers + s
        pre = self._prefix(L) + "."
        t0 = time.time()
        b0 = self.reader.snapshot().get("weights", {}).get("bytes", 0)
        with torch.device("meta"):
            blk = M.DSparkBlock(L, a)
        blk.ffn.experts = nn.ModuleList()
        want = [pre + n for n, _ in blk.named_parameters() if self.has(pre + n)]
        for c in list(want):
            if c.endswith(".weight") and self.has(c[:-6] + "scale") and c[:-6] + "scale" not in want:
                want.append(c[:-6] + "scale")
        data = self.fetch(want)
        self._materialize(blk, data, prefix=pre)
        del data
        at = blk.attn
        assert at.compress_ratio == 0 and at.compressor is None and at.indexer is None
        at.freqs_cis = self._freqs_cis(False)  # ratio 0: plain RoPE, no YaRN (L681-L688)
        at.window_kv_cache = torch.zeros(a.max_batch_size, a.window_size, a.head_dim, device=dev)
        at.register_forward_pre_hook(_dspark_ctx_hook)
        blk.embed = self.embed
        blk.head = _DraftHead(self)
        n_routed, k = a.get_moe_config(L)
        assert blk.ffn.gate.weight.shape[0] == n_routed
        blk.ffn = PackedMoE(M, dataclasses.replace(a, n_activated_experts=k), L, blk.ffn.gate.weight,
                            blk.ffn.gate.bias, blk.ffn.shared_experts, self.store, allowed=None,
                            tiebreak=self.tiebreak, gate_gemm=self.gate_gemm, expert_ids=None, group=self.expert_group)
        left = [n for n, t in list(blk.named_parameters()) + list(blk.named_buffers()) if t.is_meta and "_ex." not in n]
        assert not left, left
        self.load_stats["spine_s"] += time.time() - t0
        self.load_stats["spine_bytes_fetched"] += self.reader.snapshot().get("weights", {}).get("bytes", 0) - b0
        if isinstance(self.store, ResidentExpertStore):
            self._load_experts(L, n_routed)
        return blk

    def swap_keep(self, new_keep: P.KeepSpec):
        """Switch a resident pruned model to another expert-subset: re-plan, re-slice the gate, reuse experts that
        both sets keep (already on the device), fetch the others. The spine is untouched."""
        assert self.keep is not None and isinstance(self.store, ResidentExpertStore)
        src = self.src
        bp = P.plan(src, new_keep, P.BuildOptions(drop_vision=True), config=src.read_json("config.json"))
        old_keep, self.keep, self.bp = self.keep, new_keep, bp
        cfg = P.pruned_configs(bp, src)["inference/config.json"]
        self.args = make_args(self.M, cfg, self.args.max_seq_len, self.args.max_batch_size)
        for L in self.layers:
            old_ids = list(old_keep.keep[f"layers.{L}"])
            new_ids = list(new_keep.keep[f"layers.{L}"])
            pos = {o: j for j, o in enumerate(old_ids)}
            reuse = {i: tuple(t[pos[o]].clone() for t in self.store.layers[L]) for i, o in enumerate(new_ids)
                     if o in pos}
            self.store.drop_layer(L)
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            d = self.fetch([f"layers.{L}.ffn.gate.weight", f"layers.{L}.ffn.gate.bias"])
            moe = self.blocks[L].ffn
            moe.gate_w = d[f"layers.{L}.ffn.gate.weight"].to(self.device).float()
            moe.gate_b = d[f"layers.{L}.ffn.gate.bias"].to(self.device).float()
            moe.n_experts, moe.expert_ids = len(new_ids), new_ids
            self._load_experts(L, len(new_ids), reuse)
            del reuse

    # ---------------------------------------------------------------- forward
    def resident_bytes(self) -> dict:
        seen, spine = set(), 0
        for blk in self.blocks.values():
            for t in list(blk.parameters()) + list(blk.buffers()):
                if t.is_meta or id(t) in seen:
                    continue
                seen.add(id(t))
                spine += t.numel() * t.element_size()
        moe_gate = sum(b.ffn.gate_w.numel() * 4 + b.ffn.gate_b.numel() * 4 for b in self.blocks.values())
        emb = 0 if self.embed.weight is None else self.embed.weight.numel() * 2
        return {"spine_blocks": spine, "gates_f32": moe_gate, "embed": emb, "head": self.head_w.numel() * 2,
                "experts_packed": self.store.resident_bytes()}

    def head_logits(self, x: torch.Tensor, chunk: int = 16384) -> torch.Tensor:
        """ParallelHead (fp32 weight, inference/model.py:L999-L1019) with the bf16 weight upcast per vocab chunk."""
        xf = x.float()
        V = self.head_w.shape[0]
        out = torch.empty(*xf.shape[:-1], V, dtype=F32, device=xf.device)
        for v0 in range(0, V, chunk):
            out[..., v0:v0 + chunk] = F.linear(xf, self.head_w[v0:v0 + chunk].float())
        return out

    def _device_ctx(self):
        """The default-device context forward() runs the model under (as the reference does with its default device).
        Any tensor factory inside it that names no device lands on ``self.device``: host-side tensors must say
        ``device="cpu"``. A seam: the placement audit test wraps it."""
        return torch.device(self.device)

    @torch.inference_mode()
    def forward(self, ids: torch.Tensor, start_pos: int, full_logits: bool = False) -> torch.Tensor:
        """ids: [B, S] (CPU long). start_pos == 0: prefill (resets every cache); else S must be 1 (decode),
        as in the reference. Returns fp32 logits [B, V] (last position) or [B, S, V]."""
        M, a = self.M, self.args
        ids = ids.cpu().long()
        hashes = self.hasher(ids, start_pos, None)  # [B, S, n_engram_layers, n_cols], CPU
        if self.engram is not None:
            for L in self.layers:
                blk = self.blocks[L]
                if blk.engram is not None:
                    self.engram.prefetch(L, hashes[:, :, blk.engram.layer_hash_index, :].numpy())
        with self._device_ctx():
            h = self.embed(ids.to(self.device))
            h = h.unsqueeze(2).repeat(1, 1, a.hc_mult, 1)
            pre = M.make_identity_pre_mix(h, a.hc_mult)
            hid = []
            blk = None
            for L in self.layers:
                blk = self.blocks[L]
                if blk.engram is not None:
                    h = blk.engram(h, hashes[:, :, blk.engram.layer_hash_index, :], None)
                if self.capture_dspark and L in a.dspark_target_layer_ids:
                    hid.append(h.mean(dim=2))
                h, pre = blk(h, start_pos, pre, None)
            h = blk.hc_pre(h, pre)
            x = self.norm(h)
            if not full_logits:
                x = x[:, -1]
            self.main_hidden = torch.cat(hid, dim=-1) if hid else None
            return self.head_logits(x)

    @torch.inference_mode()
    def draft(self, token_ids: torch.Tensor, start_pos: int, main_hidden: torch.Tensor | None = None):
        """One DSpark pass, ``Transformer.forward_spec`` (inference/model.py:L1277-L1285), greedy.

        ``main_hidden``: the target layers' block inputs averaged over the hc copies (default: what the last
        forward() captured). ``start_pos == 0``: seeds every stage's window ring from all S positions of
        ``main_hidden`` (the prompt) and returns None. Else ``main_hidden`` is [B, 1, .] for main position
        ``start_pos``: its KV goes into ring slot ``start_pos % window`` and the block after ``token_ids`` (the main
        model's next token, position start_pos + 1) is drafted. Returns (ids [B, block + 1] with ids[:, 0] =
        token_ids, so ids[:, i] is the draft for position start_pos + 1 + i; logits [B, block, V] incl. the Markov
        bias; confidence [B, block], raw head output)."""
        assert self.mtp, "call load_dspark() first"
        mh = self.main_hidden if main_hidden is None else main_hidden
        assert mh is not None, "no captured main_hidden: run forward() with the DSpark head loaded"
        with self._device_ctx():
            tid = token_ids.to(self.device, torch.long).view(-1)
            h, main_x = self.mtp[0].forward_embed(mh.to(self.device), tid)
            pre = self.M.make_identity_pre_mix(h, self.dspark_args.hc_mult)
            for blk in self.mtp:
                h, pre = blk(h, start_pos, pre, main_x)
            if start_pos == 0:
                return None
            return self.mtp[-1].forward_head(h, pre, tid)

    def _sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def generate(self, prompt: list[int], max_new_tokens: int, stop_ids: Iterable[int] = (1,), topk_record: int = 5,
                 time_limit_s: float | None = None) -> dict:
        """Greedy generation (batch 1). Records per step the top-k logits, wall time, and the Engram stall /
        network deltas, so throughput can be split into network, cache and compute."""
        stop = set(stop_ids)
        out, steps = [], []
        t_start = time.time()

        def snap():
            return _stats_snap(self)

        delta = _stats_delta

        s0 = snap()
        self._sync()
        t0 = time.time()
        logits = self.forward(torch.tensor([prompt]), 0)
        self._sync()
        tp = time.time() - t0
        prefill = {"tokens": len(prompt), "s": tp, **delta(s0, snap())}
        pos = len(prompt)
        while len(out) < max_new_tokens:
            top = logits[0].topk(topk_record)
            nxt = int(top.indices[0])
            rec = {"top_ids": top.indices.tolist(), "top_logits": top.values.tolist()}
            out.append(nxt)
            if nxt in stop or pos >= self.args.max_seq_len or (time_limit_s and time.time() - t_start > time_limit_s):
                rec["final"] = True
                steps.append(rec)
                break
            s0 = snap()
            t0 = time.time()
            logits = self.forward(torch.tensor([[nxt]]), pos)
            self._sync()
            rec.update(s=time.time() - t0, **delta(s0, snap()))
            steps.append(rec)
            pos += 1
        return {"prompt_len": len(prompt), "tokens": out, "prefill": prefill, "steps": steps,
                "wall_s": time.time() - t_start}


def _stats_snap(rt: V41Runtime):
    snap = rt.reader.snapshot()
    n = dict(snap.get("engram", {"bytes": 0, "requests": 0, "seconds": 0.0}))
    for cat in ("backoff", "throttle"):  # network waits (any category), reported apart from compute
        n[f"{cat}_waits"] = snap.get(cat, {}).get("requests", 0)
        n[f"{cat}_wall_s"] = snap.get(cat, {}).get("wall_s", 0.0)
    e = dict(rt.engram.stats) if rt.engram is not None else {}
    x = dict(getattr(rt.store, "stats", {}))
    return n, e, x


def _stats_delta(s0, s1) -> dict:
    """Network (Engram category: bytes, requests, request-seconds; backoff/throttle waits of any category: count
    and wall seconds), Engram cache and expert-store deltas."""
    n0, e0, x0 = s0
    n1, e1, x1 = s1
    d = {f"net_{k}": n1.get(k, 0) - n0.get(k, 0) for k in ("bytes", "requests", "seconds", "backoff_waits",
                                                            "backoff_wall_s", "throttle_waits", "throttle_wall_s")}
    d.update({f"engram_{k}": e1.get(k, 0) - e0.get(k, 0) for k in e1})
    d.update({f"expert_{k}": x1.get(k, 0) - x0.get(k, 0) for k in x1})
    return d


def generate_batch(rt: V41Runtime, prompts: list[list[int]], max_new_tokens: int, stop_ids: Iterable[int] = (1,),
                   pad_id: int = 2, topk_record: int = 5, time_limit_s: float | None = None,
                   stop_fn=None, abort_fn=None, dspark: bool = False) -> dict:
    """Greedy decode of several prompts at once (left-padded batch, one decode step for all rows).

    Exactness conditions (see :func:`mask_pad_indices`): every pad length is a multiple of 2 (the largest
    compress ratio below 1 token), so rows are grouped by prompt-length parity; and padded length + new tokens
    stays <= index_topk, so the indexer keeps every visible compressed position and pads never displace a real
    one. ``pad_id`` must be the Engram pad token (2), so n-grams reaching into the padding hash exactly like
    n-grams reaching before the sequence start. Rows that stop keep decoding (ignored) until all stop.
    ``stop_fn(prompt_index, tokens) -> bool``: optional extra stop rule per row (e.g. a closed code block).
    Per step: wall time, active rows, and network / Engram-cache / expert-store deltas.

    ``dspark``: also run the DSpark draft head (load_dspark()) after every main step, as the reference self-test
    does (inference/model.py:L1306-L1312): the rings are seeded from the prompt, then the block after each new
    token is drafted from the main position just computed. Drafts never feed back into the main model, so the
    tokens are exactly those of plain greedy decoding (checked by a test); per row the drafts, the draft
    confidences and :func:`dspark_acceptance` are returned, per group the draft time per step (``dspark_steps``,
    not part of the main step time ``s``)."""
    stop = set(stop_ids)
    a = rt.args
    if dspark:
        assert rt.mtp, "dspark=True needs rt.load_dspark()"
        block = rt.dspark_args.dspark_block_size
    groups: dict[int, list[int]] = {}
    for i, p in enumerate(prompts):
        groups.setdefault(len(p) % 2, []).append(i)
    out: dict = {"rows": [None] * len(prompts), "groups": []}
    t_all = time.time()
    for _par, rows in sorted(groups.items()):
        for c0 in range(0, len(rows), a.max_batch_size):
            chunk = rows[c0:c0 + a.max_batch_size]
            L = max(len(prompts[i]) for i in chunk)
            new = min(max_new_tokens, a.index_topk - L, a.max_seq_len - L - 1)
            pad = torch.tensor([L - len(prompts[i]) for i in chunk])
            assert bool((pad % 2 == 0).all())
            ids = torch.tensor([[pad_id] * int(pad[j]) + prompts[i] for j, i in enumerate(chunk)])
            PAD_STATE["pad"] = pad if int(pad.max()) > 0 else None
            try:
                rt._sync()
                t0 = time.time()
                sg0 = _stats_snap(rt)
                logits = rt.forward(ids, 0)
                rt._sync()
                gi = {"rows": chunk, "prompt_len": L, "pad": pad.tolist(), "prefill_s": time.time() - t0,
                      "prefill_tokens": int(sum(len(prompts[i]) for i in chunk)),
                      "prefill": _stats_delta(sg0, _stats_snap(rt)), "steps": []}
                toks: list[list[int]] = [[] for _ in chunk]
                recs: list[list] = [[] for _ in chunk]
                drafts: list[list] = [[] for _ in chunk]
                confs: list[list] = [[] for _ in chunk]
                if dspark:
                    gi["dspark_steps"] = []
                done = [False] * len(chunk)
                pos = L
                for _ in range(new):
                    top = logits.topk(topk_record, dim=-1)
                    nxt = top.indices[:, 0].tolist()
                    for j in range(len(chunk)):
                        if not done[j]:
                            toks[j].append(nxt[j])
                            recs[j].append({"top_ids": top.indices[j].tolist(), "top_logits": top.values[j].tolist()})
                            done[j] = nxt[j] in stop or bool(stop_fn and stop_fn(chunk[j], toks[j]))
                    if all(done) or pos >= a.max_seq_len - 1 or (time_limit_s and time.time() - t_all > time_limit_s):
                        break
                    if abort_fn is not None and abort_fn(len(gi["steps"]), sum(x["s"] for x in gi["steps"]), new):
                        gi["aborted"] = True
                        break
                    if dspark:  # draft the block after the token just chosen, from main position pos - 1
                        d0 = time.time()
                        t_in = torch.tensor(nxt)
                        if pos == L:  # right after the prefill: seed the rings from the prompt, then draft
                            mh = rt.main_hidden
                            rt.draft(t_in, 0, mh)
                            d_ids, _d_logits, d_conf = rt.draft(t_in, pos - 1, mh[:, -1:])
                        else:
                            d_ids, _d_logits, d_conf = rt.draft(t_in, pos - 1)
                        rt._sync()
                        d_ids, d_conf = d_ids[:, 1:].tolist(), d_conf.float().tolist()
                        for j in range(len(chunk)):
                            drafts[j].append(d_ids[j])
                            confs[j].append(d_conf[j])
                        gi["dspark_steps"].append({"pos": pos - 1, "s": time.time() - d0})
                    ss0 = _stats_snap(rt)
                    s0 = time.time()
                    logits = rt.forward(torch.tensor(nxt)[:, None], pos)
                    rt._sync()
                    gi["steps"].append({"s": time.time() - s0, "active": len(chunk) - sum(done),
                                        **_stats_delta(ss0, _stats_snap(rt))})
                    pos += 1
                gi["total"] = _stats_delta(sg0, _stats_snap(rt))
                gi["wall_s"] = time.time() - t0
                for j, i in enumerate(chunk):
                    out["rows"][i] = {"tokens": toks[j], "steps": recs[j], "prompt_len": len(prompts[i]), "pad": int(pad[j])}
                    if dspark:
                        out["rows"][i]["dspark"] = {"drafts": drafts[j][:len(toks[j])],
                                                    "confidence": confs[j][:len(toks[j])],
                                                    **dspark_acceptance(toks[j], drafts[j], block)}
                out["groups"].append(gi)
            finally:
                PAD_STATE["pad"] = None
    out["wall_s"] = time.time() - t_all
    return out


def dspark_acceptance(tokens: list[int], drafts: list[list[int]], block: int = 5) -> dict:
    """Exact greedy speculative acceptance of DSpark drafts against the main model's own greedy tokens.

    ``drafts[j]`` is the block drafted right after ``tokens[j]`` was produced; it proposes ``tokens[j+1 : j+1+block]``.
    Greedy verification accepts a drafted token iff it equals the main model's greedy token given the accepted
    prefix, and greedy decoding does not depend on the drafts, so a speculative loop accepts exactly the longest
    matching prefix (up to the numerics of a multi-token verify pass, which is not implemented).

    Per draft step j: ``accept_len[j]`` (0..block) and ``verifiable[j]`` = min(block, tokens left after j).
    Cycles of a speculative loop: start at j = 0 (the prefill's token); each iteration accepts ``accept_len[j]``,
    the verifier adds one token of its own, and the next draft starts after the last emitted token. Reported:
    ``cycles`` (accepted per iteration), ``tokens_per_iteration`` (mean accepted + 1 over iterations whose draft was
    fully verifiable), ``main_forwards_spec`` vs ``main_forwards_plain`` (verify passes vs one-token steps for the
    same tokens), and per draft slot i over every step: reached (slots < i all accepted, slot i verifiable) and
    accepted counts."""
    acc, ver = [], []
    for j in range(min(len(drafts), len(tokens))):
        avail = min(block, len(tokens) - 1 - j)
        k = 0
        while k < avail and drafts[j][k] == tokens[j + 1 + k]:
            k += 1
        acc.append(k)
        ver.append(avail)
    starts, j = [], 0
    while j < len(acc) and ver[j] > 0:
        starts.append(j)
        j += acc[j] + 1
    full = [acc[j] for j in starts if ver[j] == block]
    return {"accept_len": acc, "verifiable": ver, "cycle_starts": starts, "cycles": [acc[j] for j in starts],
            "tokens_per_iteration": (sum(full) / len(full) + 1) if full else None,
            "main_forwards_spec": len(starts), "main_forwards_plain": max(0, len(tokens) - 1),
            "slot_reached": [sum(1 for x, v in zip(acc, ver, strict=True) if x >= i and v > i) for i in range(block)],
            "slot_accepted": [sum(1 for x in acc if x > i) for i in range(block)]}


# ============================================================================ memory arithmetic


def memory_plan(experts_per_layer: list[int], spine_runtime_bytes: int, *, kv_bytes: int = 0,
                transient_bytes: int = 0, engram_cache_bytes: int = 0, context_bytes: int = 0) -> dict:
    """Bytes a fully resident pruned model needs: packed experts (exact: count x 18,800,640 B) + the spine as
    held at runtime + caches + transients. Inputs other than the expert counts come from the caller."""
    experts = sum(experts_per_layer) * EXPERT_BYTES
    total = experts + spine_runtime_bytes + kv_bytes + transient_bytes + engram_cache_bytes + context_bytes
    return {"experts_packed": experts, "spine": spine_runtime_bytes, "kv": kv_bytes, "transient": transient_bytes,
            "engram_cache": engram_cache_bytes, "context": context_bytes, "total": total,
            "total_gib": total / 2**30}


def kv_cache_bytes(args, max_seq_len: int, batch: int = 1, elem: int = 2) -> int:
    """Bytes of the reference caches as allocated here (bf16, not the packed FP8/FP4 record): window ring per
    layer, compressed KV and index keys at KV-source layers, compressor tails, Engram hash ids."""
    n = 0
    for L in range(args.n_layers):
        n += batch * args.window_size * args.head_dim * elem
        r = args.compress_ratios[L]
        if L in args.kv_source_layers and r:
            n += batch * (max_seq_len // r) * (args.head_dim + args.index_head_dim) * elem
            if r > 1:
                n += 2 * batch * r * args.head_dim * 4
    n += batch * max_seq_len * 8
    return n
