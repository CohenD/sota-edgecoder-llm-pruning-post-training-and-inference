"""Teacher-forced fidelity metrics of a modified model against the unmodified reference.

Full-vocabulary reference distributions are too large to store, so the reference is kept as its
top-K token log-probabilities plus a tail bucket. KL is computed between the two distributions
coarsened onto those K+1 outcomes; by the data-processing inequality this is a lower bound on
the full-vocabulary KL (tight when the reference's top-K mass is close to 1, which is recorded).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class Reference:
    ids: torch.Tensor  # [N, K] int32
    logp: torch.Tensor  # [N, K] float32
    tail: torch.Tensor  # [N] float32 log of remaining mass
    argmax: torch.Tensor  # [N] int32
    nll: torch.Tensor  # [N] float32 (next-token NLL of the reference)

    @classmethod
    def from_logits(cls, logits: torch.Tensor, labels: torch.Tensor, k: int = 64) -> Reference:
        lp = F.log_softmax(logits.float(), -1)
        top, ids = lp.topk(k, -1)
        mass = top.exp().sum(-1).clamp(max=1 - 1e-7)
        return cls(ids.int(), top, torch.log1p(-mass), lp.argmax(-1).int(), -lp.gather(-1, labels[:, None])[:, 0])

    @staticmethod
    def cat(refs: list[Reference]) -> Reference:
        return Reference(*(torch.cat([getattr(r, f) for r in refs]) for f in ("ids", "logp", "tail", "argmax", "nll")))


def compare(ref: Reference, logits: torch.Tensor, labels: torch.Tensor) -> dict[str, torch.Tensor]:
    lq = F.log_softmax(logits.float(), -1)
    q_top = lq.gather(-1, ref.ids.long())
    q_tail = torch.log1p(-q_top.exp().sum(-1).clamp(max=1 - 1e-7))
    p = torch.cat([ref.logp, ref.tail[:, None]], -1)
    q = torch.cat([q_top, q_tail[:, None]], -1)
    kl = (p.exp() * (p - q)).sum(-1).clamp(min=0)
    return {
        "kl": kl,
        "top1_agree": (lq.argmax(-1).int() == ref.argmax).float(),
        "nll": -lq.gather(-1, labels[:, None])[:, 0],
    }


def summarize(per_token: dict[str, torch.Tensor], ref_nll: torch.Tensor) -> dict[str, float]:
    n = per_token["nll"].numel()
    d_nll = per_token["nll"] - ref_nll
    return {
        "kl_mean": float(per_token["kl"].mean()),
        "kl_p95": float(per_token["kl"].quantile(0.95)),
        "top1_agree": float(per_token["top1_agree"].mean()),
        "nll": float(per_token["nll"].mean()),
        "ref_nll": float(ref_nll.mean()),
        "delta_nll": float(d_nll.mean()),
        "delta_nll_se": float(d_nll.std() / n**0.5),  # paired standard error (tokens not independent: optimistic)
        "n_tokens": n,
    }
