"""Layer-local capability recovery for a pruned MoE layer, trained on cached inputs (no backprop through the model).

Setting: one MoE layer ``y(x) = sum_k w_k(x) E_k(x) + S(x)`` (top-k routed experts plus a shared expert) whose routed
experts were partly removed. The pruned layer re-routes over the kept experts. Each adapter below is trained to make the
pruned layer's output match the unpruned layer's output on the *same* input ``x`` (hidden-state reconstruction), using
tensors that a streamed forward pass can cache for one layer at a time:

  * ``x``          [T, D]     the MoE input (after the FFN norm);
  * ``target``     [T, D]     the unpruned MoE output on ``x`` (routed + shared), fp32;
  * ``cand``       [T, C]     the C kept experts with the highest *unadapted* biased score per token (global ids);
  * ``ecand``      [T, C, D]  the unweighted outputs ``E_c(x_t)`` of those candidates;
  * ``shared_out`` [T, D]     ``S(x)``; ``shared_act`` [T, I] the shared expert's SwiGLU activation (for its LoRA);
  * expert activations for (token, candidate) pairs whose expert carries a LoRA.

Adapters (``LayerAdapter``), all zero-initialised so that the adapted layer equals the pruned layer at step 0:

  * router: an additive correction to the selection-only bias of the kept experts (``db``) and an update of the kept
    experts' gate rows, either full (``dW`` [K, D]) or low rank (``U`` [K, r] ``V`` [r, D]);
  * shared LoRA: ``S'(x) = S(x) + B_s A_s a_s(x)`` on the shared expert's down projection input ``a_s``;
  * expert LoRA: the same on the down projection of selected kept experts (``E'_e = E_e + B_e A_e a_e``).

The gate follows the DeepSeek-V3/V4 rule: scores ``s = f(x W^T / temp)`` (f = sqrt(softplus), sigmoid or softmax),
selection ``top-k(s + b)`` over allowed experts, weights ``s`` of the selected experts renormalised and times
``route_scale``. During training the hard top-k over the C candidates is kept in the forward pass; its gradient is the
gradient of a sigmoid relaxation around the k/k+1 boundary (straight-through). With fewer than k + 1 candidates the
selection cannot change. At deployment (``adapted_route``) the adapted router selects over all kept experts; tokens
whose adapted top-k leaves the cached candidate set are counted by ``candidate_escape``.

Nothing here is tuned; hyperparameters come from the caller.
"""

from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import nn

F32 = torch.float32


# ---------------------------------------------------------------------------------------------- gate
@dataclass(frozen=True)
class GateSpec:
    topk: int
    route_scale: float = 1.0
    norm_topk_prob: bool = True
    temp: float = 1.0
    score_func: str = "sqrtsoftplus"


def score_fn(logits: torch.Tensor, spec: GateSpec) -> torch.Tensor:
    z = logits / spec.temp
    if spec.score_func == "softmax":
        return z.softmax(-1)
    if spec.score_func == "sigmoid":
        return z.sigmoid()
    if spec.score_func == "sqrtsoftplus":
        return F.softplus(z).sqrt()
    raise ValueError(spec.score_func)


def reference_route(x: torch.Tensor, W: torch.Tensor, bias: torch.Tensor, spec: GateSpec,
                    allowed: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """The gate rule with removed experts excluded before top-k (prune + re-route)."""
    scores = score_fn(F.linear(x.float(), W.float()), spec)
    biased = scores + bias
    if allowed is not None:
        biased = biased.masked_fill(~allowed, float("-inf"))
    idx = biased.topk(spec.topk, dim=-1)[1]
    w = scores.gather(1, idx)
    if spec.norm_topk_prob and spec.topk > 1:
        w = w / (w.sum(-1, keepdim=True) + 1e-20)
    return w * spec.route_scale, idx


def topc_candidates(x: torch.Tensor, W: torch.Tensor, bias: torch.Tensor, kept: torch.Tensor, C: int,
                    spec: GateSpec) -> torch.Tensor:
    """[T, C] global ids of the C kept experts with the highest unadapted biased score (descending)."""
    scores = score_fn(F.linear(x.float(), W.float()), spec)
    biased = (scores + bias).masked_fill(~kept.view(1, -1), float("-inf"))
    C = min(C, int(kept.sum()))
    return biased.topk(C, dim=-1)[1]


def swiglu_act(x: torch.Tensor, w1: torch.Tensor, w3: torch.Tensor, limit: float = 0.0, lin=F.linear) -> torch.Tensor:
    """SwiGLU activation in fp32 (DeepSeek V4 clamp: up on both sides, gate from above)."""
    gate = lin(x, w1).float()
    up = lin(x, w3).float()
    if limit > 0:
        up = up.clamp(-limit, limit)
        gate = gate.clamp(max=limit)
    return F.silu(gate) * up


# ---------------------------------------------------------------------------------------------- adapter
@dataclass
class AdapterConfig:
    router: bool = True
    router_rank: int | None = 16  # None = full update of the kept gate rows
    train_bias: bool = True
    shared_rank: int = 0
    shared_full: bool = False  # True: LoRA on the shared expert's w1, w3 (up) and w2 (down); False: w2 only
    expert_rank: int = 0
    expert_ids: tuple[int, ...] = ()
    seed: int = 0

    def name(self) -> str:
        parts = []
        if self.router:
            parts.append("router" + ("" if self.router_rank is None else f"r{self.router_rank}") + ("+b" if self.train_bias else ""))
        if self.shared_rank:
            parts.append(f"shared{'Full' if self.shared_full else ''}LoRA{self.shared_rank}")
        if self.expert_rank and self.expert_ids:
            parts.append(f"expertLoRA{self.expert_rank}x{len(self.expert_ids)}")
        return "+".join(parts) or "none"


class LayerAdapter(nn.Module):
    def __init__(self, kept: torch.Tensor, dim: int, inter_dim: int, cfg: AdapterConfig):
        super().__init__()
        self.cfg = cfg
        n_exp = kept.numel()
        kept_ids = kept.nonzero().flatten()
        self.register_buffer("kept_ids", kept_ids, persistent=True)
        slot = torch.full((n_exp,), -1, dtype=torch.long)
        slot[kept_ids] = torch.arange(len(kept_ids))
        self.register_buffer("slot", slot, persistent=True)
        K = len(kept_ids)
        g = torch.Generator().manual_seed(cfg.seed)
        self.db = self.dW = self.U = self.V = None
        if cfg.router:
            if cfg.train_bias:
                self.db = nn.Parameter(torch.zeros(K, dtype=F32))
            if cfg.router_rank is None:
                self.dW = nn.Parameter(torch.zeros(K, dim, dtype=F32))
            else:
                self.U = nn.Parameter(torch.zeros(K, cfg.router_rank, dtype=F32))
                self.V = nn.Parameter(torch.randn(cfg.router_rank, dim, generator=g, dtype=F32) / math.sqrt(dim))
        self.As = self.Bs = self.A1 = self.B1 = self.A3 = self.B3 = None
        if cfg.shared_rank:
            self.As = nn.Parameter(torch.randn(cfg.shared_rank, inter_dim, generator=g, dtype=F32) / math.sqrt(inter_dim))
            self.Bs = nn.Parameter(torch.zeros(dim, cfg.shared_rank, dtype=F32))
            if cfg.shared_full:
                self.A1 = nn.Parameter(torch.randn(cfg.shared_rank, dim, generator=g, dtype=F32) / math.sqrt(dim))
                self.B1 = nn.Parameter(torch.zeros(inter_dim, cfg.shared_rank, dtype=F32))
                self.A3 = nn.Parameter(torch.randn(cfg.shared_rank, dim, generator=g, dtype=F32) / math.sqrt(dim))
                self.B3 = nn.Parameter(torch.zeros(inter_dim, cfg.shared_rank, dtype=F32))
        eids = [int(e) for e in cfg.expert_ids] if cfg.expert_rank else []
        for e in eids:
            assert bool(kept[e]), f"expert LoRA on a removed expert {e}"
        eslot = torch.full((n_exp,), -1, dtype=torch.long)
        if eids:
            eslot[torch.tensor(eids)] = torch.arange(len(eids))
        self.register_buffer("eslot", eslot, persistent=True)
        self.Ae = self.Be = None
        if eids:
            self.Ae = nn.Parameter(torch.randn(len(eids), cfg.expert_rank, inter_dim, generator=g, dtype=F32) / math.sqrt(inter_dim))
            self.Be = nn.Parameter(torch.zeros(len(eids), dim, cfg.expert_rank, dtype=F32))

    # ---- pieces
    def kept_logit_delta(self, x: torch.Tensor) -> torch.Tensor | None:
        """[T, K] change of the kept experts' gate logits (before temperature)."""
        if self.dW is not None:
            return F.linear(x.float(), self.dW)
        if self.U is not None:
            return F.linear(F.linear(x.float(), self.V), self.U)
        return None

    def shared_delta_full(self, x, g, u, W2f: torch.Tensor, limit: float) -> torch.Tensor:
        """Change of the shared expert's output under the full LoRA (fp32, no activation quantisation):
        W2 (a' - a) + B_s A_s a', with a = silu(clamp(g)) * clamp(u) from the cached pre-activations g = w1 x, u = w3 x
        and a' the same with g + B1 A1 x, u + B3 A3 x."""
        xf = x.float()

        def act(gg, uu):
            if limit > 0:
                uu = uu.clamp(-limit, limit)
                gg = gg.clamp(max=limit)
            return F.silu(gg) * uu

        g0, u0 = g.float(), u.float()
        a0 = act(g0, u0)
        a1 = act(g0 + F.linear(F.linear(xf, self.A1), self.B1), u0 + F.linear(F.linear(xf, self.A3), self.B3))
        return F.linear(a1 - a0, W2f) + F.linear(F.linear(a1, self.As), self.Bs)

    def shared_delta(self, act: torch.Tensor) -> torch.Tensor | None:
        if self.As is None:
            return None
        return F.linear(F.linear(act.float(), self.As), self.Bs)

    def expert_delta(self, e: int, act: torch.Tensor) -> torch.Tensor | None:
        s = int(self.eslot[e]) if self.Ae is not None else -1
        if s < 0:
            return None
        return F.linear(F.linear(act.float(), self.Ae[s]), self.Be[s])

    def has_expert_lora(self, e: int) -> bool:
        return self.Ae is not None and int(self.eslot[e]) >= 0

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    # ---- deployment routing over all kept experts
    @torch.no_grad()
    def route(self, x: torch.Tensor, W: torch.Tensor, bias: torch.Tensor, spec: GateSpec,
              cand_C: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Adapted routing over the kept experts. With ``cand_C`` the selection is two-stage, as in training: the C kept
        experts with the highest UNADAPTED biased score, then top-k by the adapted biased score among them."""
        logits = F.linear(x.float(), W.float())
        allowed = (self.slot >= 0).view(1, -1).expand(x.shape[0], -1)
        if cand_C is not None:
            base = (score_fn(logits, spec) + bias.float()).masked_fill(~allowed, float("-inf"))
            cidx = base.topk(min(cand_C, int(allowed[0].sum())), dim=-1)[1]
            allowed = torch.zeros_like(allowed).scatter_(1, cidx, True)
        d = self.kept_logit_delta(x)
        if d is not None:
            logits[:, self.kept_ids] += d
        scores = score_fn(logits, spec)
        b = bias.float().clone().expand_as(scores).clone()
        if self.db is not None:
            b[:, self.kept_ids] += self.db
        biased = (scores + b).masked_fill(~allowed, float("-inf"))
        idx = biased.topk(spec.topk, dim=-1)[1]
        w = scores.gather(1, idx)
        if spec.norm_topk_prob and spec.topk > 1:
            w = w / (w.sum(-1, keepdim=True) + 1e-20)
        return w * spec.route_scale, idx


def adapted_route(x, W, bias, kept, adapter: LayerAdapter | None, spec: GateSpec, cand_C: int | None = None):
    if adapter is None:
        return reference_route(x, W, bias, spec, kept.view(1, -1).expand(x.shape[0], -1))
    return adapter.route(x, W, bias, spec, cand_C)


# ---------------------------------------------------------------------------------------------- cached batch
@dataclass
class LayerBatch:
    """Cached tensors for one input set at one layer. Rows may mix training and held-out tokens (``rows`` selects)."""

    x: torch.Tensor                      # [T, D]
    cand: torch.Tensor                   # [T, C] global expert ids
    ecand: torch.Tensor                  # [T, C, D] unweighted expert outputs (bf16 ok)
    shared_out: torch.Tensor             # [T, D]
    target: torch.Tensor                 # [T, D] fp32
    row_w: torch.Tensor                  # [T] loss weight per row
    shared_act: torch.Tensor | None = None   # [T, I]
    shared_g: torch.Tensor | None = None     # [T, I] w1 x of the shared expert (full shared LoRA)
    shared_u: torch.Tensor | None = None     # [T, I] w3 x
    shared_w2: torch.Tensor | None = None    # [D, I] fp32 shared down projection (full shared LoRA)
    swiglu_limit: float = 0.0
    pair_t: torch.Tensor | None = None       # [P] row of a (row, candidate) pair whose expert has an activation cached
    pair_c: torch.Tensor | None = None       # [P] candidate slot
    pair_act: torch.Tensor | None = None     # [P, I]
    act_experts: tuple[int, ...] = ()        # experts whose activations are cached
    meta: dict = field(default_factory=dict)

    @staticmethod
    def empty(x: torch.Tensor, cand: torch.Tensor, inter_dim: int | None = None, act_experts=(), dtype=torch.bfloat16):
        T, C = cand.shape
        D = x.shape[1]
        b = LayerBatch(x=x, cand=cand, ecand=torch.zeros(T, C, D, dtype=dtype), shared_out=torch.zeros(T, D, dtype=F32),
                       target=torch.zeros(T, D, dtype=F32), row_w=torch.ones(T, dtype=F32), act_experts=tuple(int(e) for e in act_experts))
        if act_experts:
            m = torch.isin(cand, torch.tensor(list(b.act_experts), dtype=cand.dtype))
            b.pair_t, b.pair_c = m.nonzero(as_tuple=True)
            b.pair_act = torch.zeros(len(b.pair_t), inter_dim, dtype=dtype)
            b.meta["pair_index"] = {}
        return b

    def rows_for(self, e: int) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.where(self.cand == e)

    def put(self, e: int, t: torch.Tensor, c: torch.Tensor, out: torch.Tensor, act: torch.Tensor | None = None):
        self.ecand[t, c] = out.to(self.ecand.dtype)
        if act is not None and self.pair_t is not None and e in self.act_experts:
            sel = (self.cand[self.pair_t, self.pair_c] == e).nonzero().flatten()
            # pair order for expert e is the row-major order of torch.where, same as (t, c) from rows_for
            assert len(sel) == len(t)
            self.pair_act[sel] = act.to(self.pair_act.dtype)

    def nbytes(self) -> int:
        tot = 0
        for v in (self.x, self.cand, self.ecand, self.shared_out, self.target, self.row_w, self.shared_act, self.pair_t,
                  self.pair_c, self.pair_act, self.shared_g, self.shared_u, self.shared_w2):
            if v is not None:
                tot += v.numel() * v.element_size()
        return tot


def prepare(b: LayerBatch, W: torch.Tensor, bias: torch.Tensor, spec: GateSpec, kept_ids: torch.Tensor,
            chunk: int = 256) -> None:
    """Precompute the training statistics of a filled batch (exact reformulation of the loss):
    base kept logits ``lk0`` [T, K]; candidate slots ``cs``; candidate biases ``zb``; per-token Gram matrices of the
    candidate outputs ``G_t = E_t E_t^T`` [T, C, C], ``h_t = E_t r_t`` and ``c_t = |r_t|^2`` with the residual
    ``r_t = target_t - shared_out_t``; ``tn_t = |target_t|^2``. Then for routing weights ``w_t`` and an extra additive
    term ``Delta_t`` (LoRA): ``|y_t - target_t|^2 = w^T G w - 2 w^T h + c + 2 w^T E Delta - 2 r.Delta + |Delta|^2``."""
    T, C = b.cand.shape
    slot = torch.full((W.shape[0],), -1, dtype=torch.long)
    slot[kept_ids] = torch.arange(len(kept_ids))
    cs = slot[b.cand]
    assert (cs >= 0).all(), "candidate outside the kept set"
    lk0 = torch.empty(T, len(kept_ids), dtype=F32)
    G = torch.empty(T, C, C, dtype=torch.float64)
    h = torch.empty(T, C, dtype=torch.float64)
    c = torch.empty(T, dtype=torch.float64)
    tn = torch.empty(T, dtype=torch.float64)
    Wk = W.float()[kept_ids]
    for a in range(0, T, chunk):
        z = slice(a, min(T, a + chunk))
        lk0[z] = F.linear(b.x[z].float(), Wk)
        E = b.ecand[z].double()
        r = (b.target[z].double() - b.shared_out[z].double())
        G[z] = E @ E.transpose(1, 2)
        h[z] = (E @ r.unsqueeze(-1)).squeeze(-1)
        c[z] = r.pow(2).sum(-1)
        tn[z] = b.target[z].double().pow(2).sum(-1)
        del E, r
    b.meta["prep"] = {"lk0": lk0, "cs": cs, "zb": bias.float()[b.cand], "G": G, "h": h, "c": c, "tn": tn,
                      "kept_ids": kept_ids.clone(), "spec": spec}


def _route_weights(ad, b: LayerBatch, rows, W, bias, spec: GateSpec, ste_temp: float, grad: bool):
    """Routing weights over the cached candidates [R, C] (hard top-k forward; straight-through relaxation backward)."""
    k = spec.topk
    P = b.meta.get("prep")
    if P is not None:
        lk = P["lk0"][rows]
        cs = P["cs"][rows]
        zb = P["zb"][rows]
    else:
        kept_ids = ad.kept_ids if ad is not None else torch.unique(b.cand)
        slot = torch.full((W.shape[0],), -1, dtype=torch.long)
        slot[kept_ids] = torch.arange(len(kept_ids))
        lk = F.linear(b.x[rows].float(), W.float()[kept_ids])
        cs = slot[b.cand[rows]]
        assert (cs >= 0).all(), "candidate outside the kept set"
        zb = bias.float()[b.cand[rows]]
    if ad is not None:
        d = ad.kept_logit_delta(b.x[rows])
        if d is not None:
            lk = lk + d
    if spec.score_func == "softmax":  # softmax normalises over all experts: depends on removed experts
        raise NotImplementedError("softmax gate not supported")
    s = score_fn(lk, spec).gather(1, cs)
    z = s + zb
    if ad is not None and ad.db is not None:
        z = z + ad.db[cs]
    C = z.shape[1]
    if k < C:
        top = z.topk(k, dim=-1)
        hard = torch.zeros_like(z).scatter_(1, top.indices, 1.0)
        if grad:
            zs = z.sort(-1, descending=True).values
            tau = (0.5 * (zs[:, k - 1] + zs[:, k])).detach().unsqueeze(1)
            soft = torch.sigmoid((z - tau) / ste_temp)
            m = hard + soft - soft.detach()
        else:
            m = hard
    else:
        hard = torch.ones_like(z)
        m = hard
    num = s * m
    w = num / (num.sum(-1, keepdim=True) + 1e-20) if (spec.norm_topk_prob and k > 1) else num
    return w * spec.route_scale, hard.bool()


def _lora_delta(ad, b: LayerBatch, rows, w) -> torch.Tensor | None:
    """Sum of the LoRA contributions [R, D] (shared delta + routing-weighted expert deltas), or None."""
    if ad is None or (ad.As is None and ad.Ae is None and ad.A1 is None):
        return None
    R = len(rows)
    out = torch.zeros(R, b.x.shape[1], dtype=F32)
    if ad.A1 is not None:
        assert b.shared_g is not None and b.shared_w2 is not None
        out = out + ad.shared_delta_full(b.x[rows], b.shared_g[rows], b.shared_u[rows], b.shared_w2, b.swiglu_limit)
    elif ad.As is not None:
        assert b.shared_act is not None
        out = out + ad.shared_delta(b.shared_act[rows])
    if ad.Ae is not None and b.pair_t is not None and len(b.pair_t):
        pos = torch.full((b.x.shape[0],), -1, dtype=torch.long)
        pos[rows] = torch.arange(R)
        keep = pos[b.pair_t] >= 0
        pt, pc, pa = b.pair_t[keep], b.pair_c[keep], b.pair_act[keep]
        ridx = pos[pt]
        sl = ad.eslot[b.cand[pt, pc]]
        parts, where = [], []
        for s_ in sl.unique().tolist():
            if s_ < 0:
                continue
            q = (sl == s_).nonzero().flatten()
            d = F.linear(F.linear(pa[q].float(), ad.Ae[s_]), ad.Be[s_])
            parts.append(w[ridx[q], pc[q]].unsqueeze(1) * d)
            where.append(ridx[q])
        if parts:
            out = out.index_add(0, torch.cat(where), torch.cat(parts))
    return out


def student_output(ad: LayerAdapter | None, b: LayerBatch, W: torch.Tensor, bias: torch.Tensor, spec: GateSpec,
                   rows: torch.Tensor | None = None, ste_temp: float = 0.05, grad: bool = True):
    """Adapted pruned-layer output on cached rows. Returns (y [R, D] fp32, hard selection mask [R, C] bool)."""
    rows = torch.arange(b.x.shape[0]) if rows is None else rows
    w, hard = _route_weights(ad, b, rows, W, bias, spec, ste_temp, grad)
    if grad and w.requires_grad:
        y = torch.einsum("rc,rcd->rd", w, b.ecand[rows].float())
    else:
        y = torch.empty(len(rows), b.x.shape[1], dtype=F32)
        for a in range(0, len(rows), 512):  # bounded fp32 temporaries
            z = slice(a, a + 512)
            y[z] = torch.einsum("rc,rcd->rd", w[z], b.ecand[rows[z]].float())
    y = y + b.shared_out[rows].float()
    d = _lora_delta(ad, b, rows, w)
    if d is not None:
        y = y + d
    return y, hard


def batch_loss(ad, b: LayerBatch, rows, W, bias, spec: GateSpec, ste_temp: float = 0.05, grad: bool = True):
    """Row-weighted NMSE of the adapted output on ``rows`` via the prepared Gram statistics (``prepare``).
    Returns (loss, hard selection mask)."""
    P = b.meta["prep"]
    w, hard = _route_weights(ad, b, rows, W, bias, spec, ste_temp, grad)
    w64 = w.double()
    G, h, c = P["G"][rows], P["h"][rows], P["c"][rows]
    e = (w64.unsqueeze(1) @ G @ w64.unsqueeze(2)).squeeze(-1).squeeze(-1) - 2 * (w64 * h).sum(-1) + c
    d = _lora_delta(ad, b, rows, w)
    if d is not None:
        r = b.target[rows].float() - b.shared_out[rows].float()
        ed = torch.einsum("rcd,rd->rc", b.ecand[rows].float(), d)
        e = e + (2 * (w * ed).sum(-1) - 2 * (r * d).sum(-1) + d.pow(2).sum(-1)).double()
    rw = b.row_w[rows].double()
    return (rw * e).sum() / (rw * P["tn"][rows]).sum(), hard


def nmse(y: torch.Tensor, t: torch.Tensor, w: torch.Tensor | None = None) -> torch.Tensor:
    e = (y.float() - t.float()).pow(2).sum(-1)
    n = t.float().pow(2).sum(-1)
    if w is None:
        return e.sum() / n.sum()
    return (w * e).sum() / (w * n).sum()


# ---------------------------------------------------------------------------------------------- training
@dataclass
class TrainConfig:
    steps: int = 300
    lr_router: float = 1e-3
    lr_bias: float = 1e-2
    lr_lora: float = 1e-3
    weight_decay: float = 0.0
    eval_every: int = 10
    patience: int = 5
    ste_temp: float = 0.05
    batch_rows: int = 0      # 0 = full batch
    grad_clip: float = 1.0
    seed: int = 0
    # auto_scale: learning rates become dimensionless. Router U and bias db: lr x (median top-k boundary gap of the
    # unadapted biased scores on the training rows); LoRA B: lr_lora x (rms per coordinate of the unadapted pruned
    # layer's error; shared up-projections: pre-activation rms x error rms / routed-output rms); projections V and
    # A: data-normalised at init (unit std of x V^T and a A^T on the training rows) with lr_proj x (their entry rms);
    # STE temperature: ste_temp x gap.
    auto_scale: bool = False
    lr_proj: float = 0.01


def boundary_gap(b: LayerBatch, rows, spec: GateSpec) -> float:
    """Median over rows of z_(k) - z_(k+1) (unadapted biased candidate scores)."""
    P = b.meta["prep"]
    s = score_fn(P["lk0"][rows], spec).gather(1, P["cs"][rows]) + P["zb"][rows]
    zs = s.sort(-1, descending=True).values
    k = spec.topk
    if zs.shape[1] <= k:
        return 1.0
    return float((zs[:, k - 1] - zs[:, k]).median().clamp_min(1e-6))


def _auto_init(ad: LayerAdapter, b: LayerBatch, rows) -> None:
    with torch.no_grad():
        sub = rows[: min(len(rows), 1024)]
        if ad.V is not None:
            sd = F.linear(b.x[sub].float(), ad.V).std(0).clamp_min(1e-12)
            ad.V.div_(sd.unsqueeze(1))
        if ad.A1 is not None and b.shared_g is not None:
            for A_ in (ad.A1, ad.A3):
                A_.div_(F.linear(b.x[sub].float(), A_).std(0).clamp_min(1e-12).unsqueeze(1))
            g0, u0 = b.shared_g[sub].float(), b.shared_u[sub].float()
            if b.swiglu_limit > 0:
                g0, u0 = g0.clamp(max=b.swiglu_limit), u0.clamp(-b.swiglu_limit, b.swiglu_limit)
            a0 = F.silu(g0) * u0
            ad.As.div_(F.linear(a0, ad.As).std(0).clamp_min(1e-12).unsqueeze(1))
        elif ad.As is not None and b.shared_act is not None:
            sd = F.linear(b.shared_act[sub].float(), ad.As).std(0).clamp_min(1e-12)
            ad.As.div_(sd.unsqueeze(1))
        if ad.Ae is not None and b.pair_act is not None and len(b.pair_act):
            sl = ad.eslot[b.cand[b.pair_t, b.pair_c]]
            for s_ in range(ad.Ae.shape[0]):
                q = (sl == s_).nonzero().flatten()
                if len(q) > 1:
                    sd = F.linear(b.pair_act[q].float(), ad.Ae[s_]).std(0).clamp_min(1e-12)
                    ad.Ae[s_].div_(sd.unsqueeze(1))


def train_layer(ad: LayerAdapter, b: LayerBatch, W: torch.Tensor, bias: torch.Tensor, spec: GateSpec,
                train_rows: torch.Tensor, hold_rows: torch.Tensor, cfg: TrainConfig, warm: dict | None = None) -> dict:
    """AdamW on the adapter; early stopping on the held-out NMSE (hard forward). Restores the best state. Returns a
    log with before/after NMSE on train and held-out rows, steps, wall time and the share of rows whose selection
    changed. Calls ``prepare`` if the batch has not been prepared. ``warm``: parameters (by name, e.g. the router part
    of a fitted router-only adapter) loaded after initialisation; early stopping then starts from that state, so the
    result is never worse on the held-out rows than the warm start."""
    t0 = time.time()
    if "prep" not in b.meta:
        prepare(b, W, bias, spec, ad.kept_ids)
    groups = []
    scale = {"gap": 1.0, "res_rms": 1.0, "err_rms": 1.0}
    ste_temp = cfg.ste_temp
    if cfg.auto_scale:
        scale["gap"] = boundary_gap(b, train_rows, spec)
        P = b.meta["prep"]
        scale["res_rms"] = float((P["c"][train_rows].mean() / b.x.shape[1]).sqrt())
        with torch.no_grad():  # rms per coordinate of the unadapted pruned layer's error (the thing LoRA must fit)
            sub = train_rows[: min(len(train_rows), 1024)]
            y0, _ = student_output(None, b, W, bias, spec, sub, grad=False)
            scale["err_rms"] = float((y0 - b.target[sub].float()).pow(2).mean().sqrt().clamp_min(1e-12))
            del y0
        ste_temp = cfg.ste_temp * scale["gap"]
        _auto_init(ad, b, train_rows)
    if warm:
        with torch.no_grad():
            sd = ad.state_dict()
            for k, v in warm.items():
                assert k in sd and sd[k].shape == v.shape, k
                sd[k].copy_(v)
    rms = lambda p: float(p.detach().pow(2).mean().sqrt().clamp_min(1e-12))  # noqa: E731
    if cfg.auto_scale:
        for p in (ad.dW, ad.U):
            if p is not None:
                groups.append({"params": [p], "lr": cfg.lr_router * scale["gap"], "weight_decay": cfg.weight_decay})
        if ad.V is not None:
            groups.append({"params": [ad.V], "lr": cfg.lr_proj * rms(ad.V), "weight_decay": 0.0})
        if ad.db is not None:
            groups.append({"params": [ad.db], "lr": cfg.lr_bias * scale["gap"], "weight_decay": 0.0})
        for p in (ad.As, ad.Ae, ad.A1, ad.A3):
            if p is not None:
                groups.append({"params": [p], "lr": cfg.lr_proj * rms(p), "weight_decay": 0.0})
        for p in (ad.Bs, ad.Be):
            if p is not None:
                groups.append({"params": [p], "lr": cfg.lr_lora * scale["err_rms"], "weight_decay": cfg.weight_decay})
        for p, pre in ((ad.B1, b.shared_g), (ad.B3, b.shared_u)):  # up-projection LoRA in pre-activation units
            if p is not None:
                pr = float(pre[train_rows[:1024]].float().pow(2).mean().sqrt())
                rel = scale["err_rms"] / max(scale["res_rms"], 1e-12)  # relative size of the error
                groups.append({"params": [p], "lr": cfg.lr_lora * pr * rel, "weight_decay": cfg.weight_decay})
    else:
        rp = [p for p in (ad.dW, ad.U, ad.V) if p is not None]
        if rp:
            groups.append({"params": rp, "lr": cfg.lr_router, "weight_decay": cfg.weight_decay})
        if ad.db is not None:
            groups.append({"params": [ad.db], "lr": cfg.lr_bias, "weight_decay": 0.0})
        lp = [p for p in (ad.As, ad.Bs, ad.Ae, ad.Be, ad.A1, ad.B1, ad.A3, ad.B3) if p is not None]
        if lp:
            groups.append({"params": lp, "lr": cfg.lr_lora, "weight_decay": cfg.weight_decay})
    opt = torch.optim.AdamW(groups) if groups else None

    def ev(rows, a=ad):
        with torch.no_grad():
            hard = []
            num = den = 0.0
            for i in range(0, len(rows), 1024):
                r = rows[i:i + 1024]
                loss, hd = batch_loss(a, b, r, W, bias, spec, grad=False)
                rw = float((b.row_w[r].double() * b.meta["prep"]["tn"][r]).sum())
                num += float(loss) * rw
                den += rw
                hard.append(hd)
            return num / den, torch.cat(hard)

    before_tr, hard0_tr = ev(train_rows, None)
    before_ho, hard0_ho = ev(hold_rows, None)
    before = {"train": before_tr, "hold": before_ho}
    init_hold = ev(hold_rows)[0] if warm else before["hold"]
    best = {"hold": init_hold, "step": 0, "state": copy.deepcopy(ad.state_dict())}
    hist = []
    bad = 0
    g = torch.Generator().manual_seed(cfg.seed)
    step = 0
    if opt is not None:
        for step in range(1, cfg.steps + 1):
            rows = train_rows
            if cfg.batch_rows and cfg.batch_rows < len(train_rows):
                rows = train_rows[torch.randperm(len(train_rows), generator=g)[:cfg.batch_rows]]
            loss, _ = batch_loss(ad, b, rows, W, bias, spec, ste_temp=ste_temp, grad=True)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if cfg.grad_clip:
                torch.nn.utils.clip_grad_norm_([p for gr in groups for p in gr["params"]], cfg.grad_clip)
            opt.step()
            if step % cfg.eval_every == 0 or step == cfg.steps:
                h, _ = ev(hold_rows)
                hist.append((step, float(loss.detach()), h))
                if h < best["hold"] - 1e-7:
                    best = {"hold": h, "step": step, "state": copy.deepcopy(ad.state_dict())}
                    bad = 0
                else:
                    bad += 1
                    if bad >= cfg.patience:
                        break
    ad.load_state_dict(best["state"])
    tr, hard_tr = ev(train_rows)
    ho, hard_ho = ev(hold_rows)
    changed = lambda h0, h1: float((h0 != h1).any(-1).float().mean())  # noqa: E731
    return {"before": before, "after": {"train": tr, "hold": ho}, "best_step": best["step"], "steps_run": step,
            "hist": hist, "wall_s": time.time() - t0, "n_params": ad.n_params(), "adapter": ad.cfg.name(),
            "sel_changed_frac": {"train": changed(hard0_tr, hard_tr), "hold": changed(hard0_ho, hard_ho)},
            "n_train_rows": len(train_rows), "n_hold_rows": len(hold_rows), "scale": scale, "ste_temp": ste_temp,
            "warm_hold": init_hold if warm else None}


def candidate_escape(idx: torch.Tensor, cand: torch.Tensor) -> float:
    """Fraction of tokens whose selected experts are not all inside their cached candidate set."""
    inside = (idx.unsqueeze(-1) == cand.unsqueeze(1)).any(-1)  # [T, k]
    return float((~inside).any(-1).float().mean())


def most_loaded(cand: torch.Tensor, topk: int, rows: torch.Tensor, n: int) -> list[int]:
    """Experts most often in the unadapted top-k (first k candidates, which are sorted by biased score)."""
    sel = cand[rows, :topk].flatten()
    cnt = torch.bincount(sel, minlength=int(cand.max()) + 1)
    order = sorted(range(len(cnt)), key=lambda e: (-int(cnt[e]), e))
    return [e for e in order[:n] if cnt[e] > 0]
