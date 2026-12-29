"""Expert subset criteria, per-layer k, per-sequence masks, mask bypass and recovery adapters on tiny models."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from edgecoder.routing import expert_selection as ks  # noqa: E402
from edgecoder.routing.patch import RoutingController  # noqa: E402
from edgecoder.routing.policies import FixedK, MaskBypass, NativeTopK  # noqa: E402

pytestmark = pytest.mark.ml


def _tiny():
    torch.manual_seed(0)
    cfg = transformers.MiniCPM5MoeConfig(
        vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=3, num_attention_heads=4,
        num_key_value_heads=2, max_position_embeddings=64, head_dim=8, moe_intermediate_size=16, n_routed_experts=16,
        num_experts_per_tok=4, n_shared_experts=1, routed_scaling_factor=3.66, first_k_dense_replace=0)
    return transformers.AutoModelForCausalLM.from_config(cfg).eval()


def test_observer_counts_and_contribution_match_direct_computation():
    model = _tiny()
    ctl = RoutingController(model, NativeTopK())
    ids = torch.randint(0, 128, (2, 8))
    obs = ks.ExpertObserver(model, ctl.n_experts, contribution=True, seq_len=8)
    with torch.no_grad(), obs:
        model(ids)
        obs.count_windows(2)
    assert obs.freq.sum(1).tolist() == [2 * 8 * 4] * ctl.n_layers  # every token selects top-4
    # direct contribution for layer 0, one expert, via the experts' own weights
    block = ctl.blocks[0][1]
    hid = {}
    h = block.experts.register_forward_hook(lambda m, a, o: hid.update(h=a[0], i=a[1], w=a[2]))
    with torch.no_grad():
        model(ids)
    h.remove()
    e = int(hid["i"][0, 0])
    rows, slots = torch.where(hid["i"] == e)
    x = hid["h"][rows]
    g, u = torch.nn.functional.linear(x, block.experts.gate_up_proj[e]).chunk(2, -1)
    f = torch.nn.functional.linear(block.experts.act_fn(g) * u, block.experts.down_proj[e])
    want = float((hid["w"][rows, slots].float() * f.float().norm(dim=-1)).sum())
    assert obs.contrib[0, e] == pytest.approx(want, rel=1e-4)
    assert obs.sink_experts(0.5).sum(1).max() >= 1  # position-0 counts recorded


def test_keep_masks_equal_size_and_protection():
    score = np.random.default_rng(0).random((3, 16))
    protect = np.zeros((3, 16), dtype=bool)
    protect[:, np.argmin(score[0])] = True
    m = ks.keep_masks(score, 6, protect)
    assert all(int(v.sum()) == 6 for v in m.values())
    assert bool(m[0][np.argmin(score[0])])
    r = ks.random_masks(3, 16, 6, seed=1)
    assert all(int(v.sum()) == 6 for v in r.values()) and ks.mask_digest(r) != ks.mask_digest(ks.random_masks(3, 16, 6, 2))


def test_allocate_layer_k_budget_and_greedy():
    prof = np.array([[0.5, 0.3, 0.1, 0.1], [0.9, 0.05, 0.03, 0.02]])
    k = ks.allocate_layer_k(prof, mean_k=2.5, k_min=1)
    assert sum(k) == 5 and k[0] > k[1]


def test_per_sequence_masks_and_layer_policies():
    model = _tiny()
    ctl = RoutingController(model, NativeTopK())
    ids = torch.randint(0, 128, (2, 6))
    m_a = torch.zeros(16, dtype=torch.bool)
    m_a[:8] = True
    m_b = ~m_a
    with torch.no_grad():
        ctl.set_expert_masks({li: m_a for li in range(ctl.n_layers)})
        ya = model(ids[:1]).logits
        ctl.set_expert_masks({li: m_b for li in range(ctl.n_layers)})
        yb = model(ids[1:]).logits
        ctl.set_expert_masks({li: torch.stack([m_a, m_b]) for li in range(ctl.n_layers)})
        y = model(ids).logits
    assert torch.allclose(y[0], ya[0], atol=1e-5) and torch.allclose(y[1], yb[0], atol=1e-5)
    with torch.no_grad():
        ctl.set_expert_masks(None)
        ctl.set_layer_policies({li: FixedK(k=2, renorm=False) for li in range(ctl.n_layers)})
        y2 = model(ids).logits
        ctl.set_layer_policies(None)
        ctl.set_policy(FixedK(k=2, renorm=False))
        y3 = model(ids).logits
    assert torch.allclose(y2, y3)


def test_mask_bypass_extremes():
    model = _tiny()
    ctl = RoutingController(model, NativeTopK())
    ids = torch.randint(0, 128, (1, 6))
    mask = torch.zeros(16, dtype=torch.bool)
    mask[:6] = True
    with torch.no_grad():
        ctl.set_expert_masks({li: mask for li in range(ctl.n_layers)})
        masked = model(ids).logits
        ctl.set_policy(MaskBypass(NativeTopK(), 1.01))  # every token bypasses -> native
        always = model(ids).logits
        ctl.set_policy(MaskBypass(NativeTopK(), 0.0))  # nobody bypasses -> masked
        never = model(ids).logits
        ctl.set_expert_masks(None)
        ctl.set_policy(NativeTopK())
        native = model(ids).logits
    assert torch.allclose(always, native, atol=1e-5) and torch.allclose(never, masked, atol=1e-5)


def test_recovery_zero_init_identity_and_router_restore():
    from edgecoder.train.recovery import Recovery, _adapted_forward

    model = _tiny()
    ctl = RoutingController(model, NativeTopK())
    ids = torch.randint(0, 128, (2, 6))
    with torch.no_grad():
        ref = model(ids).logits
    rec = Recovery(model, ctl, {"params": "router+expert_lora", "loss": "kd", "lora_r": 2})
    rec._setup()
    with torch.no_grad():
        out = model(ids).logits  # eager adapted forward, B = 0
    assert torch.allclose(out, ref, atol=1e-5)
    for _, b in ctl.blocks:
        b.gate.weight.data.add_(0.1)
    with torch.no_grad(), rec.teacher():
        t = model(ids).logits
    assert torch.allclose(t, ref, atol=1e-5)
    rec._restore_forward()
    rec.restore_router()
    with torch.no_grad():
        assert torch.allclose(model(ids).logits, ref, atol=1e-5)
    assert callable(_adapted_forward)
