"""Cheap capability recovery for a modified MoE (expert expert subsets, reduced k), trained in place.

The modified model is the routed model as currently configured on a `RoutingController`
(policy, per-layer policies and keep-masks). The teacher is the *unmodified* model, obtained from
the same weights by temporarily clearing the masks/policies, disabling adapters and restoring the
original router weights, so no second copy of the model is held in memory.

Trainable parameter sets (`params`):
  * "router"       -- router weight matrices only (`gate.weight`); the selection bias is a frozen buffer;
  * "expert_lora"  -- rank-r adapters on the kept experts' fused projections (gate_up, down);
  * "router+expert_lora".
Losses (`loss`):
  * "kd"     -- token-level forward KL(teacher || student) on the next-token distribution;
  * "ce"     -- next-token cross-entropy on the data (SFT);
  * "hidden" -- MSE between student and teacher MoE-block outputs, normalised per layer by the
                teacher's mean squared norm (layer-wise reconstruction).
Loss positions: assistant (response) tokens for kd/ce; all non-pad tokens for hidden.

Expert adapters use an eager experts forward that adds the low-rank path to the activations
(x A^T B^T), never to the bf16 weights, so small updates are not rounded away. For evaluation the
adapters are merged into the weights (`merge_expert_lora`), the standard deployment form.
Layout assumption (asserted): fused experts with `gate_up_proj` [E, 2I, H], `down_proj` [E, H, I],
`act_fn`, gate/up halves in that order -- the transformers-5 layout of DeepSeek-V3-style models
(incl. MiniCPM5). Hyperparameters are supplied by the caller; nothing here is tuned.
"""

from __future__ import annotations

import math
import time
from contextlib import contextmanager

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint


# ---- expert adapters ----------------------------------------------------------------------------
class ExpertLoRA(nn.Module):
    def __init__(self, experts: nn.Module, kept: torch.Tensor, r: int, alpha: float):
        super().__init__()
        for a in ("gate_up_proj", "down_proj", "act_fn"):
            assert hasattr(experts, a), f"experts module lacks {a}: unsupported layout"
        E, two_i, H = experts.gate_up_proj.shape
        assert experts.down_proj.shape == (E, H, two_i // 2), "unexpected fused expert layout"
        dev = experts.gate_up_proj.device
        self.register_buffer("kept", kept.nonzero().flatten().to(dev), persistent=False)
        slot = torch.full((E,), -1, dtype=torch.long)
        slot[kept.nonzero().flatten()] = torch.arange(int(kept.sum()))
        self.register_buffer("slot", slot.to(dev), persistent=False)
        n, inter = int(kept.sum()), two_i // 2
        self.scale = alpha / r
        self.A1 = nn.Parameter(torch.randn(n, r, H, device=dev) / math.sqrt(H))
        self.B1 = nn.Parameter(torch.zeros(n, two_i, r, device=dev))
        self.A2 = nn.Parameter(torch.randn(n, r, inter, device=dev) / math.sqrt(inter))
        self.B2 = nn.Parameter(torch.zeros(n, H, r, device=dev))
        self.enabled = True


def _adapted_forward(experts: nn.Module, lora: ExpertLoRA | None):
    """Eager experts forward (differentiable in hidden states, routing weights and adapters)."""

    def forward(hidden_states, top_k_index, top_k_weights):
        out = torch.zeros_like(hidden_states)
        live = top_k_weights != 0
        with torch.no_grad():
            hit = torch.unique(top_k_index[live]).tolist()
        for e in hit:
            tok, pos = torch.where((top_k_index == e) & live)
            x = hidden_states[tok]
            gu = F.linear(x, experts.gate_up_proj[e])
            s = int(lora.slot[e]) if lora is not None and lora.enabled else -1
            if s >= 0:
                gu = gu + ((x.float() @ lora.A1[s].T) @ lora.B1[s].T * lora.scale).to(gu.dtype)
            g, u = gu.chunk(2, dim=-1)
            h = experts.act_fn(g) * u
            y = F.linear(h, experts.down_proj[e])
            if s >= 0:
                y = y + ((h.float() @ lora.A2[s].T) @ lora.B2[s].T * lora.scale).to(y.dtype)
            out.index_add_(0, tok, (y * top_k_weights[tok, pos, None]).to(out.dtype))
        return out

    return forward


@torch.no_grad()
def merge_expert_lora(experts: nn.Module, lora: ExpertLoRA) -> None:
    for s, e in enumerate(lora.kept.tolist()):
        experts.gate_up_proj[e] += (lora.B1[s] @ lora.A1[s] * lora.scale).to(experts.gate_up_proj.dtype)
        experts.down_proj[e] += (lora.B2[s] @ lora.A2[s] * lora.scale).to(experts.down_proj.dtype)


# ---- data ---------------------------------------------------------------------------------------
def build_examples(tok, rows: list[tuple[str, str]], max_len: int) -> list[dict]:
    """Chat-format (user, assistant) pairs -> input ids + a mask of assistant positions."""
    out = []
    for user, assistant in rows:
        msgs = [{"role": "user", "content": user}]
        try:
            prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except Exception:
            prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        p_ids = tok(prompt, add_special_tokens=False).input_ids
        a_ids = [*tok(assistant, add_special_tokens=False).input_ids, tok.eos_token_id]
        ids = (p_ids + a_ids)[:max_len]
        mask = ([0] * len(p_ids) + [1] * len(a_ids))[:max_len]
        if sum(mask) >= 8:
            out.append({"ids": ids, "mask": mask})
    return out


def _batches(examples, micro_bs, pad_id, device, seed):
    g = torch.Generator().manual_seed(seed)
    while True:
        for i in torch.randperm(len(examples), generator=g).split(micro_bs):
            ex = [examples[j] for j in i.tolist()]
            T = max(len(e["ids"]) for e in ex)
            ids = torch.full((len(ex), T), pad_id, dtype=torch.long)
            att = torch.zeros((len(ex), T), dtype=torch.long)
            lm = torch.zeros((len(ex), T), dtype=torch.bool)
            for b, e in enumerate(ex):  # right padding
                n = len(e["ids"])
                ids[b, :n] = torch.tensor(e["ids"])
                att[b, :n] = 1
                lm[b, :n] = torch.tensor(e["mask"], dtype=torch.bool)
            yield ids.to(device), att.to(device), lm.to(device)


# ---- trainer ------------------------------------------------------------------------------------
class Recovery:
    def __init__(self, model: nn.Module, ctl, spec: dict, log=print):
        self.model, self.ctl, self.spec, self.log = model, ctl, spec, log
        self.params = spec.get("params", "router")
        self.loss_kind = spec.get("loss", "kd")
        self.router_orig = {li: b.gate.weight.detach().clone() for li, (_, b) in enumerate(ctl.blocks)}
        self.loras: dict[int, ExpertLoRA] = {}
        self._orig_fwd = {li: b.experts.forward for li, (_, b) in enumerate(ctl.blocks)}

    # -- teacher / student switching
    @contextmanager
    def teacher(self):
        masks, pol, lpol = self.ctl.expert_masks, self.ctl.policy, self.ctl.layer_policies
        from edgecoder.routing.policies import NativeTopK

        cur = {li: b.gate.weight.data.clone() for li, (_, b) in enumerate(self.ctl.blocks)} if "router" in self.params else None
        self.ctl.set_expert_masks(None)
        self.ctl.set_policy(NativeTopK())
        self.ctl.set_layer_policies(None)
        for lo in self.loras.values():
            lo.enabled = False
        if cur is not None:
            for li, (_, b) in enumerate(self.ctl.blocks):
                b.gate.weight.data.copy_(self.router_orig[li])
        try:
            yield
        finally:
            if cur is not None:
                for li, (_, b) in enumerate(self.ctl.blocks):
                    b.gate.weight.data.copy_(cur[li])
            for lo in self.loras.values():
                lo.enabled = True
            self.ctl.set_expert_masks(masks)
            self.ctl.set_policy(pol)
            self.ctl.set_layer_policies(lpol)

    def _setup(self) -> list[nn.Parameter]:
        for p in self.model.parameters():
            p.requires_grad_(False)
        train: list[nn.Parameter] = []
        r, alpha = int(self.spec.get("lora_r", 8)), float(self.spec.get("lora_alpha", 16))
        for li, (_, b) in enumerate(self.ctl.blocks):
            lora = None
            if "expert_lora" in self.params:
                m = self.ctl.expert_masks.get(li)
                kept = m.cpu() if m is not None and m.dim() == 1 else torch.ones(b.gate.weight.shape[0], dtype=torch.bool)
                lora = ExpertLoRA(b.experts, kept, r, alpha)
                self.loras[li] = lora
                train += list(lora.parameters())
            b.experts.forward = _adapted_forward(b.experts, lora)
            if "router" in self.params:
                b.gate.weight.requires_grad_(True)
                train.append(b.gate.weight)
        return train

    def _restore_forward(self):
        for li, (_, b) in enumerate(self.ctl.blocks):
            b.experts.forward = self._orig_fwd[li]
            b.gate.weight.requires_grad_(False)

    def _hidden(self, ids, att):
        return self.model.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state

    def _chunk_loss(self, hs, ht, labels, lm):
        head = self.model.lm_head
        kind = self.loss_kind

        def f(hs_c, ht_c, lab_c, m_c):
            zs = head(hs_c).float()
            if kind == "ce":
                return (F.cross_entropy(zs.flatten(0, 1), lab_c.flatten(), reduction="none") * m_c.flatten()).sum()
            zt = head(ht_c).float()
            kl = (F.softmax(zt, -1) * (F.log_softmax(zt, -1) - F.log_softmax(zs, -1))).sum(-1)
            return (kl * m_c).sum()

        total = hs.new_zeros((), dtype=torch.float32)
        C = int(self.spec.get("loss_chunk", 512))
        for s in range(0, hs.shape[1], C):
            sl = slice(s, s + C)
            args = (hs[:, sl], ht[:, sl] if ht is not None else hs[:, sl].detach(), labels[:, sl], lm[:, sl].float())
            total = total + (checkpoint(f, *args, use_reentrant=False) if hs.requires_grad else f(*args))
        return total

    def train(self, tok, examples: list[dict], device) -> dict:
        trainable = self._setup()
        n_train = sum(p.numel() for p in trainable)
        steps, micro, accum = int(self.spec["steps"]), int(self.spec.get("micro_batch", 4)), int(self.spec.get("grad_accum", 4))
        lr, warm = float(self.spec["lr"]), int(self.spec.get("warmup", 10))
        opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=float(self.spec.get("weight_decay", 0.0)),
                                betas=(0.9, 0.95))
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: min(1.0, (s + 1) / max(warm, 1)) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
        if self.spec.get("grad_checkpointing", True) and hasattr(self.model, "gradient_checkpointing_enable"):
            self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.model.train()
        it = _batches(examples, micro, tok.pad_token_id, device, int(self.spec.get("seed", 0)))
        hist, t0, tokens = [], time.time(), 0
        budget_s = float(self.spec.get("max_minutes", 1e9)) * 60
        for step in range(steps):
            opt.zero_grad(set_to_none=True)
            acc_loss, acc_n = 0.0, 0
            for _ in range(accum):
                ids, att, lm = next(it)
                labels = torch.roll(ids, -1, dims=1)
                lm_next = torch.roll(lm, -1, dims=1)
                lm_next[:, -1] = False
                n = int(lm_next.sum())
                tokens += int(att.sum())
                ht = None
                if self.loss_kind in ("kd", "hidden"):
                    with torch.no_grad(), self.teacher():
                        if self.loss_kind == "hidden":
                            t_out = self._block_outputs(ids, att)
                        else:
                            ht = self._hidden(ids, att)
                if self.loss_kind == "hidden":
                    loss = self._hidden_loss(ids, att, t_out, att.bool())
                    denom = 1.0
                else:
                    hs = self._hidden(ids, att)
                    loss = self._chunk_loss(hs, ht, labels, lm_next)
                    denom = max(n, 1)
                (loss / denom / accum).backward()
                acc_loss += float(loss.detach()) / denom
                acc_n += 1
            torch.nn.utils.clip_grad_norm_(trainable, float(self.spec.get("grad_clip", 1.0)))
            opt.step()
            sched.step()
            hist.append({"step": step, "loss": acc_loss / acc_n, "lr": sched.get_last_lr()[0],
                         "elapsed_s": round(time.time() - t0, 1), "tokens": tokens})
            if step % max(1, steps // 20) == 0 or step == steps - 1:
                self.log(f"  recovery step {step}/{steps} loss {acc_loss / acc_n:.6g} tok {tokens}")
            if time.time() - t0 > budget_s:
                self.log(f"  recovery stopped by max_minutes at step {step}")
                break
        self.model.eval()
        if hasattr(self.model, "gradient_checkpointing_disable"):
            self.model.gradient_checkpointing_disable()
        for li, lora in self.loras.items():
            merge_expert_lora(self.ctl.blocks[li][1].experts, lora)
        self._restore_forward()
        for p in trainable:
            p.requires_grad_(False)
        peak = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else None
        return {"trainable_params": n_train, "steps_done": len(hist), "train_tokens": tokens, "peak_gib": peak,
                "wall_s": round(time.time() - t0, 1), "history": hist}

    # -- layer-wise reconstruction
    def _block_outputs(self, ids, att):
        outs = {}
        hs = [b.register_forward_hook(lambda m, a, o, li=li: outs.__setitem__(li, o.detach()))
              for li, (_, b) in enumerate(self.ctl.blocks)]
        try:
            self._hidden(ids, att)
        finally:
            for h in hs:
                h.remove()
        return outs

    def _hidden_loss(self, ids, att, t_out, keep):
        outs = {}
        hs = [b.register_forward_hook(lambda m, a, o, li=li: outs.__setitem__(li, o))
              for li, (_, b) in enumerate(self.ctl.blocks)]
        try:
            self._hidden(ids, att)
        finally:
            for h in hs:
                h.remove()
        k = keep.unsqueeze(-1).float()
        loss = 0.0
        for li, t in t_out.items():
            s = outs[li]
            num = (((s.float() - t.float()) ** 2) * k).sum()
            den = ((t.float() ** 2) * k).sum() + 1e-6
            loss = loss + num / den
        return loss / max(len(t_out), 1)

    def restore_router(self) -> None:
        for li, (_, b) in enumerate(self.ctl.blocks):
            b.gate.weight.data.copy_(self.router_orig[li])

    def trained_state(self) -> dict[str, torch.Tensor]:
        st = {}
        if "router" in self.params:
            st |= {f"router.{li}": b.gate.weight.detach().cpu() for li, (_, b) in enumerate(self.ctl.blocks)}
        for li, lo in self.loras.items():
            st |= {f"lora.{li}.{n}": p.detach().cpu() for n, p in lo.named_parameters()}
            st[f"lora.{li}.kept"] = lo.kept.cpu()
        return st
