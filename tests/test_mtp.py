"""MTP head assembly from a checkpoint matches a hand-built reference (tiny DeepSeek-V3)."""

import json

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
from safetensors.torch import save_file  # noqa: E402

from edgecoder.runtime.mtp import MTPHead  # noqa: E402
from edgecoder.runtime.streamed import StreamedCausalLM  # noqa: E402

pytestmark = pytest.mark.ml


def test_mtp_head_matches_reference(tmp_path):
    torch.manual_seed(0)
    kw = dict(vocab_size=64, hidden_size=32, intermediate_size=64, num_attention_heads=4, num_key_value_heads=4,
              max_position_embeddings=64, moe_intermediate_size=16, n_routed_experts=8, num_experts_per_tok=2,
              n_shared_experts=1, n_group=1, topk_group=1, first_k_dense_replace=1, q_lora_rank=None,
              kv_lora_rank=16, qk_rope_head_dim=4, qk_nope_head_dim=4, v_head_dim=8, tie_word_embeddings=False)
    full = transformers.AutoModelForCausalLM.from_config(transformers.DeepseekV3Config(num_hidden_layers=3, **kw))
    full.eval()
    H, V = 32, 64
    extra = {"enorm.weight": torch.rand(H) + 0.5, "hnorm.weight": torch.rand(H) + 0.5,
             "eh_proj.weight": torch.randn(H, 2 * H) * 0.1, "shared_head.norm.weight": torch.rand(H) + 0.5,
             "shared_head.head.weight": torch.randn(V, H) * 0.1, "embed_tokens.weight": torch.randn(V, H)}
    sd = {k: v.contiguous() for k, v in full.state_dict().items()}
    # checkpoint: layers 0-1 are the main model, layer 2 is the MTP decoder layer (DeepSeek layout)
    ckpt = {k: v for k, v in sd.items()}
    ckpt.update({f"model.layers.2.{k}": v for k, v in extra.items()})
    save_file(ckpt, str(tmp_path / "model.safetensors"))
    cfg = transformers.DeepseekV3Config(num_hidden_layers=2, num_nextn_predict_layers=1, **kw)
    cfg.save_pretrained(tmp_path)
    sm = StreamedCausalLM(tmp_path, dtype=torch.float32)
    mtp = MTPHead(sm)
    ids = torch.randint(0, V, (2, 9))
    normed = sm.run(ids)["default"]
    out = mtp(sm.last_prenorm["default"], ids)
    # reference with the fully loaded modules
    base = full.model
    layer = base.layers[2]
    rms = lambda x, w: (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + cfg.rms_norm_eps)) * w  # noqa: E731
    h = sm.last_prenorm["default"][:, :-1]
    e = torch.nn.functional.embedding(ids[:, 1:], extra["embed_tokens.weight"])
    x = torch.cat([rms(e, extra["enorm.weight"]), rms(h, extra["hnorm.weight"])], -1) @ extra["eh_proj.weight"].T
    pos = torch.arange(8).unsqueeze(0)
    mask = transformers.masking_utils.create_causal_mask(config=cfg, inputs_embeds=x[:1], attention_mask=None,
                                                         cache=None, position_ids=pos)
    with torch.no_grad():
        y = layer(x, position_embeddings=base.rotary_emb(x[:1], pos), attention_mask=mask, position_ids=pos,
                  cache=None, use_cache=False)
    ref = rms(y, extra["shared_head.norm.weight"]) @ extra["shared_head.head.weight"].T
    assert out.shape == (2, 8, V) and normed.shape == (2, 9, H)
    torch.testing.assert_close(out, ref.float(), rtol=1e-4, atol=1e-4)
    assert json.loads((tmp_path / "config.json").read_text())["num_hidden_layers"] == 2
