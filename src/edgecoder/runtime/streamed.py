"""Layer-streamed execution of Hugging Face decoder-only models on memory-constrained hosts.

The model skeleton is built on the `meta` device; one decoder layer at a time is materialized from
the safetensors checkpoint (memory-mapped), applied to the hidden states of *all* sequences, and
released. Peak memory is roughly one layer's weights plus activations, so a 23 GB checkpoint runs
in a 15 GB container and the same mechanism scales to checkpoints far larger than RAM.

Exactness: the layer forward is transformers' own module code; only weight loading is ours
(tests/test_streamed.py checks bit-for-bit agreement with the fully loaded model).

Several *variants* (e.g. routing policies) can be carried through the same pass: each layer's
weights are loaded once and applied to every variant's hidden states.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterable
from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn
from transformers import AutoConfig, AutoModelForCausalLM
from transformers.masking_utils import create_causal_mask

_FUSED = re.compile(r"^(?P<prefix>.*\.experts)\.(?P<kind>gate_up_proj|down_proj)$")


class CheckpointReader:
    """Memory-mapped access to (possibly sharded) safetensors checkpoints."""

    def __init__(self, model_dir: str | Path):
        self.dir = Path(model_dir)
        idx = self.dir / "model.safetensors.index.json"
        if idx.exists():
            self.weight_map: dict[str, str] = json.loads(idx.read_text())["weight_map"]
        else:
            f = self.dir / "model.safetensors"
            with safe_open(f, "pt") as h:
                self.weight_map = {k: f.name for k in h.keys()}  # noqa: SIM118
        self._handles: dict[str, object] = {}

    def __contains__(self, name: str) -> bool:
        return name in self.weight_map

    def get(self, name: str) -> torch.Tensor:
        shard = self.weight_map[name]
        h = self._handles.get(shard)
        if h is None:
            h = self._handles[shard] = safe_open(self.dir / shard, "pt")
        return h.get_tensor(name)

    def keys_with_prefix(self, prefix: str) -> list[str]:
        return [k for k in self.weight_map if k.startswith(prefix)]


# Module-name -> checkpoint-name renames that transformers applies at load time but a raw
# checkpoint reader does not (e.g. MiniCPM5 stores q_proj; the model calls it q_gate_proj).
_CKPT_ALIASES = ((".self_attn.q_gate_proj.", ".self_attn.q_proj."),)


def _resolve_tensor(reader: CheckpointReader, name: str) -> torch.Tensor:
    if name in reader:
        return reader.get(name)
    for model_part, ckpt_part in _CKPT_ALIASES:
        alias = name.replace(model_part, ckpt_part)
        if alias != name and alias in reader:
            return reader.get(alias)
    m = _FUSED.match(name)
    if m:  # checkpoint stores experts individually: fuse as transformers' conversion does
        prefix, kind = m.group("prefix"), m.group("kind")
        n = 0
        while f"{prefix}.{n}.down_proj.weight" in reader:
            n += 1
        if n == 0:
            raise KeyError(name)
        if kind == "gate_up_proj":
            gate = torch.stack([reader.get(f"{prefix}.{e}.gate_proj.weight") for e in range(n)])
            up = torch.stack([reader.get(f"{prefix}.{e}.up_proj.weight") for e in range(n)])
            return torch.cat([gate, up], dim=1)
        return torch.stack([reader.get(f"{prefix}.{e}.down_proj.weight") for e in range(n)])
    raise KeyError(name)


def materialize(module: nn.Module, prefix: str, reader: CheckpointReader, dtype: torch.dtype) -> None:
    """Load every persistent param/buffer of `module` from the checkpoint (assigning new storage)."""
    state = {}
    for name, t in module.state_dict(keep_vars=True).items():
        src = _resolve_tensor(reader, f"{prefix}{name}")
        if src.shape != t.shape:
            raise ValueError(f"shape mismatch for {prefix}{name}: ckpt {tuple(src.shape)} vs model {tuple(t.shape)}")
        keep_fp32 = t.dtype == torch.float32 and src.dtype == torch.float32
        state[name] = src.to(torch.float32 if keep_fp32 else dtype)
    module.load_state_dict(state, assign=True, strict=True)
    module.requires_grad_(False)
    leftovers = [n for n, t in list(module.named_parameters()) + list(module.named_buffers()) if t.is_meta]
    if leftovers:
        raise RuntimeError(f"{prefix}: tensors still on meta after load: {leftovers[:5]}")


def release(module: nn.Module) -> None:
    module.to("meta")


def load_config(model_dir: str | Path):
    """AutoConfig with int->float coercion for checkpoints written by older transformers versions
    (strict config dataclasses reject e.g. `routed_scaling_factor: 1`). The checkpoint is not modified."""
    from huggingface_hub.errors import StrictDataclassFieldValidationError
    from transformers import CONFIG_MAPPING

    try:
        return AutoConfig.from_pretrained(model_dir)
    except StrictDataclassFieldValidationError:
        pass
    d = json.loads((Path(model_dir) / "config.json").read_text())
    cls = CONFIG_MAPPING[d["model_type"]]
    for _ in range(32):
        try:
            return cls(**{k: v for k, v in d.items() if k != "model_type"})
        except StrictDataclassFieldValidationError as e:
            field = getattr(e, "field", None) or str(e).split("'")[1]
            if not isinstance(d.get(field), int):
                raise
            d[field] = float(d[field])
    raise RuntimeError("could not coerce config")


class StreamedCausalLM:
    def __init__(self, model_dir: str | Path, dtype: torch.dtype = torch.bfloat16):
        self.dir = Path(model_dir)
        self.dtype = dtype
        self.config = load_config(self.dir)
        tc = getattr(self.config, "text_config", self.config)
        layer_types = getattr(tc, "layer_types", None)
        if getattr(tc, "sliding_window", None) or (layer_types and set(layer_types) != {"full_attention"}):
            raise NotImplementedError("streamed executor currently supports full-attention decoders only")
        with torch.device("meta"):
            self.model = AutoModelForCausalLM.from_config(self.config, dtype=dtype)
        self.model.eval().requires_grad_(False)
        self.reader = CheckpointReader(self.dir)
        base = self.model.model
        self.layers: nn.ModuleList = base.layers
        # rotary inverse frequencies are non-persistent buffers computed at init: rebuild on CPU
        base.rotary_emb = type(base.rotary_emb)(config=base.config)
        materialize(base.embed_tokens, "model.embed_tokens.", self.reader, dtype)
        materialize(base.norm, "model.norm.", self.reader, dtype)
        if getattr(self.config, "tie_word_embeddings", False):
            self.model.lm_head.weight = base.embed_tokens.weight
        else:
            materialize(self.model.lm_head, "lm_head.", self.reader, dtype)

    @property
    def base(self) -> nn.Module:
        return self.model.model

    @torch.inference_mode()
    def run(
        self,
        input_ids: torch.Tensor,
        variants: Iterable[str] = ("default",),
        before_layer: Callable[[str, int], None] | None = None,
        chunk_size: int = 8,
        on_layer_loaded: Callable[[int], None] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Run all sequences ([N, S], equal length, no padding) through every layer for each variant.

        before_layer(variant, layer_idx) is called before applying a layer to a variant (e.g. to set
        that variant's routing policy). Returns final-normed hidden states per variant [N, S, H].
        """
        variants = list(variants)
        self.last_prenorm: dict[str, torch.Tensor] = {}
        n, s = input_ids.shape
        pos = torch.arange(s).unsqueeze(0)
        embeds = self.base.embed_tokens(input_ids)
        hidden = {v: embeds.clone() for v in variants}
        probe = embeds[:1]
        mask = create_causal_mask(config=self.base.config, inputs_embeds=probe, attention_mask=None,
                                  cache=None, position_ids=pos)
        pe = self.base.rotary_emb(probe, pos)
        for li, layer in enumerate(self.layers):
            materialize(layer, f"model.layers.{li}.", self.reader, self.dtype)
            if on_layer_loaded:
                on_layer_loaded(li)
            for v in variants:
                if before_layer:
                    before_layer(v, li)
                h = hidden[v]
                for c in range(0, n, chunk_size):
                    h[c:c + chunk_size] = layer(h[c:c + chunk_size], position_embeddings=pe, attention_mask=mask,
                                                position_ids=pos, cache=None, use_cache=False)
            release(layer)
        self.last_prenorm = hidden  # final hidden states before the final norm (e.g. for MTP heads)
        return {v: self.base.norm(h) for v, h in hidden.items()}

    @torch.inference_mode()
    def logits(self, normed_hidden: torch.Tensor) -> torch.Tensor:
        return self.model.lm_head(normed_hidden).float()
