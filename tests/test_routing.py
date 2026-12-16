"""Routing-policy correctness on tiny randomly initialized MoE models (no downloads)."""

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from edgecoder.routing.patch import RoutingController, find_moe_blocks  # noqa: E402
from edgecoder.routing.policies import (  # noqa: E402
    EntropyBudget,
    FixedK,
    NativeTopK,
    RelThreshold,
    RouterSemantics,
    TopP,
)

pytestmark = pytest.mark.ml


def _tiny(family: str):
    torch.manual_seed(0)
    common = dict(vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                  num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64)
    if family == "qwen3_moe":
        cfg = transformers.Qwen3MoeConfig(**common, moe_intermediate_size=16, num_experts=16,
                                          num_experts_per_tok=4, norm_topk_prob=True, head_dim=8)
    elif family == "olmoe":
        cfg = transformers.OlmoeConfig(**common, num_experts=16, num_experts_per_tok=4, norm_topk_prob=False)
    elif family == "deepseek_v3":
        cfg = transformers.DeepseekV3Config(
            **{k: v for k, v in common.items() if k != "num_key_value_heads"},
            num_key_value_heads=4, moe_intermediate_size=16, n_routed_experts=16, num_experts_per_tok=4,
            n_shared_experts=1, n_group=4, topk_group=2, first_k_dense_replace=0, routed_scaling_factor=2.5,
            q_lora_rank=16, kv_lora_rank=16, qk_rope_head_dim=4, qk_nope_head_dim=4, v_head_dim=8,
            norm_topk_prob=True)
    elif family == "minicpm5_moe":  # first GPU proxy: DeepSeek-V3-style router, 1 shared expert
        cfg = transformers.MiniCPM5MoeConfig(
            **common, head_dim=8, moe_intermediate_size=16, n_routed_experts=16, num_experts_per_tok=4,
            n_shared_experts=1, routed_scaling_factor=3.66)
    elif family == "glm4_moe_lite":  # MLA attention + sigmoid/bias router
        cfg = transformers.Glm4MoeLiteConfig(
            **{k: v for k, v in common.items() if k != "num_key_value_heads"},
            num_key_value_heads=4, moe_intermediate_size=16, n_routed_experts=16, num_experts_per_tok=4,
            n_shared_experts=1, q_lora_rank=16, kv_lora_rank=16, qk_rope_head_dim=4, qk_nope_head_dim=4,
            v_head_dim=8, first_k_dense_replace=0)
    elif family == "deepseek_v4":  # flagship router family: sqrt-softplus + selection bias; hash layers skipped
        cfg = transformers.DeepseekV4Config(
            **{**{k: v for k, v in common.items() if k != "num_key_value_heads"}, "num_hidden_layers": 4},
            num_key_value_heads=1, head_dim=16, moe_intermediate_size=16, n_routed_experts=16,
            num_experts_per_tok=4, q_lora_rank=16, o_lora_rank=16, o_groups=2, index_n_heads=2,
            index_head_dim=8, index_topk=8, qk_rope_head_dim=8)
    else:
        raise ValueError(family)
    model = transformers.AutoModelForCausalLM.from_config(cfg).eval()
    # random routers are near-uniform; perturb so selection is non-trivial, and give DeepSeek a bias
    for _, block in find_moe_blocks(model):
        block.gate.weight.data.normal_(0, 1.0)
        if hasattr(block.gate, "e_score_correction_bias"):
            block.gate.e_score_correction_bias.data.normal_(0, 0.1)
    return model


FAMILIES = ["qwen3_moe", "olmoe", "deepseek_v3", "minicpm5_moe", "glm4_moe_lite", "deepseek_v4"]


@pytest.mark.parametrize("family", FAMILIES)
def test_native_policy_is_identity(family):
    model = _tiny(family)
    ids = torch.randint(0, 128, (2, 12))
    with torch.no_grad():
        ref = model(ids).logits
        ctl = RoutingController(model, NativeTopK())
        out = model(ids).logits
        ctl.remove()
        again = model(ids).logits
    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(again, ref)


@pytest.mark.parametrize("family", FAMILIES)
def test_fixed_k_changes_output_and_matches_config_change(family):
    model = _tiny(family)
    ids = torch.randint(0, 128, (1, 10))
    # config-change baseline: normalizing routers renormalize; OLMoE-style routers just drop experts
    renorm = family != "olmoe"
    ctl = RoutingController(model, FixedK(k=2, renorm=renorm))
    with torch.no_grad(), ctl.recording_into():
        out2 = model(ids).logits
    rec = ctl.records[0].cat()
    assert rec["active"].sum(-1).eq(2).all()
    ctl.set_policy(NativeTopK())  # runtime mode switch on the same resident weights
    with torch.no_grad():
        out_native = model(ids).logits
    assert not torch.allclose(out2, out_native)
    # FixedK(k) equals the router run natively with top_k=k (the config-change baseline)
    ctl.remove()
    for _, block in find_moe_blocks(model):
        block.gate.top_k = 2
    with torch.no_grad():
        out_cfg = model(ids).logits
    torch.testing.assert_close(out2, out_cfg, rtol=1e-4, atol=1e-5)


def test_deepseek_v4_hash_layers_untouched():
    model = _tiny("deepseek_v4")
    gates = [type(b.gate).__name__ for _, b in find_moe_blocks(model)]
    assert gates == ["DeepseekV4TopKRouter"]  # 3 hash-routed layers are excluded by design


def test_policies_choose_k_semantics():
    sem = RouterSemantics(native_k=4, normalize=True)
    w = torch.tensor([[0.7, 0.1, 0.1, 0.05, 0.05], [0.25, 0.25, 0.25, 0.2, 0.05]])
    sel = w.clone()
    d = TopP(p=0.7)(sel, w, sem)
    assert d.k_per_token.tolist() == [1, 3]
    d = RelThreshold(tau=0.5)(sel, w, sem)
    assert d.k_per_token.tolist() == [1, 4]
    d = EntropyBudget(k_min=1)(sel, w, sem)
    assert d.k_per_token[0] < d.k_per_token[1]
    d = FixedK(k=2, renorm=True)(sel, w, sem)
    assert torch.allclose(d.weights.sum(-1), torch.ones(2))
    d = FixedK(k=2, renorm=False)(sel, w, sem)  # drop semantics: normalized over native top-4
    assert torch.allclose(d.weights[0].sum(), torch.tensor(0.8 / 0.95))
    # inactive slots carry zero weight and a valid duplicated index
    d = TopP(p=0.5)(sel, w, sem)
    assert (d.weights[~d.active] == 0).all()


def test_expert_mask_reroutes():
    sem = RouterSemantics(native_k=2, normalize=True)
    w = torch.tensor([[0.4, 0.3, 0.2, 0.1]])
    mask = torch.tensor([False, True, True, True])
    d = NativeTopK()(w, w, sem, mask)
    assert set(d.indices[0].tolist()) == {1, 2}


def test_union_curve_ragged_matches_fixed_length():
    from edgecoder.routing.stats import union_curve, union_curve_ragged

    torch.manual_seed(0)
    idx = torch.randint(0, 16, (3 * 24, 4), dtype=torch.int16)
    act = torch.rand(3 * 24, 4) > 0.2
    fixed = union_curve(idx, act, seq_len=24, ns=(1, 2, 4, 8))
    ragged = union_curve_ragged([(idx[i * 24:(i + 1) * 24], act[i * 24:(i + 1) * 24]) for i in range(3)],
                                ns=(1, 2, 4, 8))
    for n in fixed:
        assert ragged[n] == pytest.approx(fixed[n])


def test_protected_prune_mask_and_first_token_counts():
    import numpy as np

    from edgecoder.routing.stats import first_token_counts, protected_prune_mask

    score = np.array([5.0, 4.0, 3.0, 2.0, 1.0, 0.5])
    protect = np.array([False, False, False, False, True, False])
    m = protected_prune_mask(score, 3, protect)
    assert m.tolist() == [True, True, False, False, True, False]
    idx = torch.tensor([[4, 1], [0, 2], [5, 1], [0, 3]], dtype=torch.int16)  # 2 windows of length 2
    act = torch.ones(4, 2, dtype=torch.bool)
    c = first_token_counts(idx, act, seq_len=2, n_experts=6)
    assert c.tolist() == [0, 2, 0, 0, 1, 1]
