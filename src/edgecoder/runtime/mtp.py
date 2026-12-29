"""DeepSeek-V3-style multi-token-prediction (MTP) head, loaded from a checkpoint for teacher-forced
draft-acceptance measurements on top of StreamedCausalLM.

The MTP module at checkpoint prefix ``model.layers.{num_hidden_layers}.`` predicts token t+2 from
the main model's hidden state at t and the embedding of token t+1:

    x = eh_proj(cat(enorm(embed(tok[t+1])), hnorm(h[t])))
    x = decoder_layer(x)                      # same layer class as the main model (MoE)
    logits[t+2] = shared_head.head(shared_head.norm(x))

Whether ``h`` is the main model's final hidden state before or after its final norm differs
between implementations; ``hidden="prenorm"|"normed"`` selects it, and the right choice is checked
empirically (it gives much higher draft accuracy).
"""

from __future__ import annotations

import torch
from torch import nn
from transformers.masking_utils import create_causal_mask

from edgecoder.runtime.streamed import StreamedCausalLM, materialize


class MTPHead(nn.Module):
    def __init__(self, sm: StreamedCausalLM, layer_idx: int | None = None):
        super().__init__()
        cfg = sm.base.config
        idx = cfg.num_hidden_layers if layer_idx is None else layer_idx
        self.prefix = f"model.layers.{idx}."
        if f"{self.prefix}eh_proj.weight" not in sm.reader:
            raise KeyError(f"no MTP module at {self.prefix} in {sm.dir}")
        H, V = cfg.hidden_size, cfg.vocab_size
        norm_cls, layer_cls = type(sm.base.norm), type(sm.layers[-1])
        with torch.device("meta"):
            self.layer = layer_cls(cfg, idx)
            self.enorm = norm_cls(H, eps=cfg.rms_norm_eps)
            self.hnorm = norm_cls(H, eps=cfg.rms_norm_eps)
            self.head_norm = norm_cls(H, eps=cfg.rms_norm_eps)
            self.eh_proj = nn.Linear(2 * H, H, bias=False)
            self.head = nn.Linear(H, V, bias=False)
            self.embed = nn.Embedding(V, H)
        r, dt, p = sm.reader, sm.dtype, self.prefix
        materialize(self.layer, p, r, dt)
        materialize(self.enorm, f"{p}enorm.", r, dt)
        materialize(self.hnorm, f"{p}hnorm.", r, dt)
        materialize(self.eh_proj, f"{p}eh_proj.", r, dt)
        materialize(self.head_norm, f"{p}shared_head.norm.", r, dt)
        materialize(self.head, f"{p}shared_head.head.", r, dt)
        if f"{p}embed_tokens.weight" in r:
            materialize(self.embed, f"{p}embed_tokens.", r, dt)
        else:  # shared with the main model
            self.embed = sm.base.embed_tokens
        self.eval().requires_grad_(False)
        self._sm = sm

    @torch.inference_mode()
    def forward(self, hidden: torch.Tensor, input_ids: torch.Tensor, chunk_size: int = 8) -> torch.Tensor:
        """hidden: [N, S, H] main-model states at positions 0..S-1; input_ids: [N, S].

        Returns float logits [N, S-1, V]; row j predicts token j+2.
        """
        h, nxt = hidden[:, :-1], input_ids[:, 1:]
        n, s = nxt.shape
        pos = torch.arange(s).unsqueeze(0)
        x = self.eh_proj(torch.cat([self.enorm(self.embed(nxt)), self.hnorm(h.to(self.eh_proj.weight.dtype))], -1))
        base = self._sm.base
        mask = create_causal_mask(config=base.config, inputs_embeds=x[:1], attention_mask=None, cache=None,
                                  position_ids=pos)
        pe = base.rotary_emb(x[:1], pos)
        out = torch.empty_like(x)
        for c in range(0, n, chunk_size):
            out[c:c + chunk_size] = self.layer(x[c:c + chunk_size], position_embeddings=pe, attention_mask=mask,
                                               position_ids=pos, cache=None, use_cache=False)
        return self.head(self.head_norm(out)).float()
