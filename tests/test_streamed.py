"""The layer-streamed executor must reproduce the fully loaded model exactly."""

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from edgecoder.routing.patch import RoutingController  # noqa: E402
from edgecoder.routing.policies import FixedK  # noqa: E402
from edgecoder.runtime.streamed import StreamedCausalLM  # noqa: E402

pytestmark = pytest.mark.ml


@pytest.fixture(scope="module")
def tiny_dir(tmp_path_factory):
    torch.manual_seed(0)
    cfg = transformers.DeepseekV3Config(
        vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=3, num_attention_heads=4,
        num_key_value_heads=4, max_position_embeddings=64, moe_intermediate_size=16, n_routed_experts=8,
        num_experts_per_tok=2, n_shared_experts=1, n_group=1, topk_group=1, first_k_dense_replace=1,
        q_lora_rank=None, kv_lora_rank=16, qk_rope_head_dim=4, qk_nope_head_dim=4, v_head_dim=8,
        norm_topk_prob=True, tie_word_embeddings=False)
    model = transformers.AutoModelForCausalLM.from_config(cfg).eval()
    for n, p in model.named_parameters():
        if "gate.weight" in n:
            p.data.normal_(0, 1.0)
    d = tmp_path_factory.mktemp("tiny_dsv3")
    model.save_pretrained(d)
    return d, model


def test_streamed_matches_full_model(tiny_dir):
    d, model = tiny_dir
    ids = torch.randint(0, 128, (3, 10))
    with torch.no_grad():
        ref = model(ids).logits.float()
    sm = StreamedCausalLM(d, dtype=torch.float32)
    out = sm.logits(sm.run(ids)["default"])
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)


def test_streamed_variants_with_routing_policies(tiny_dir):
    d, model = tiny_dir
    ids = torch.randint(0, 128, (2, 9))
    ctl_ref = RoutingController(model, FixedK(k=1))
    with torch.no_grad():
        ref_k1 = model(ids).logits.float()
    ctl_ref.remove()
    with torch.no_grad():
        ref_native = model(ids).logits.float()

    sm = StreamedCausalLM(d, dtype=torch.float32)
    ctl = RoutingController(sm.model)
    policies = {"native": None, "k1": FixedK(k=1)}

    def before(v, li):
        ctl.set_policy(policies[v] or __import__("edgecoder.routing.policies", fromlist=["x"]).NativeTopK())

    hs = sm.run(ids, variants=policies, before_layer=before)
    torch.testing.assert_close(sm.logits(hs["native"]), ref_native, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(sm.logits(hs["k1"]), ref_k1, rtol=1e-5, atol=1e-5)


def test_streamed_minicpm5_q_gate_alias(tmp_path):
    """MiniCPM5 checkpoints store q_proj; the module is q_gate_proj (renamed at load by transformers)."""
    if not hasattr(transformers, "MiniCPM5MoeConfig"):
        pytest.skip("transformers without minicpm5_moe")
    torch.manual_seed(0)
    cfg = transformers.MiniCPM5MoeConfig(
        vocab_size=128, hidden_size=64, intermediate_size=128, moe_intermediate_size=32, num_hidden_layers=3,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16, n_routed_experts=16, num_experts_per_tok=4,
        n_shared_experts=1, first_k_dense_replace=1, routed_scaling_factor=3.66)
    model = transformers.AutoModelForCausalLM.from_config(cfg).to(torch.float32).eval()
    model.save_pretrained(tmp_path)
    ids = torch.randint(0, 128, (2, 7))
    with torch.no_grad():
        ref = model(ids).logits.float()
    sm = StreamedCausalLM(tmp_path, dtype=torch.float32)
    torch.testing.assert_close(sm.logits(sm.run(ids)["default"]), ref, rtol=1e-5, atol=1e-5)
