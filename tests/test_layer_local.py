"""Layer-local recovery utilities on a tiny synthetic MoE layer (sqrt-softplus gate, selection-only bias, SwiGLU)."""

import pytest

torch = pytest.importorskip("torch")

from edgecoder.train import layer_local as LL  # noqa: E402

pytestmark = pytest.mark.ml

D, I, E, K = 32, 24, 16, 4  # noqa: E741
SPEC = LL.GateSpec(topk=K, route_scale=1.5, norm_topk_prob=True)


def _layer(seed=0):
    g = torch.Generator().manual_seed(seed)
    W = torch.randn(E, D, generator=g) / D**0.5
    bias = torch.randn(E, generator=g) * 0.3
    ex = [(torch.randn(I, D, generator=g) / D**0.5, torch.randn(D, I, generator=g) / I**0.5,
           torch.randn(I, D, generator=g) / D**0.5) for _ in range(E)]
    # make removed experts close to a kept partner so that re-routing can partly recover them
    for e in range(8, E):
        p = e - 8
        ex[e] = tuple(a + 0.3 * (b - a) for a, b in zip(ex[p], ex[e], strict=True))
    sh = tuple(torch.randn(*s, generator=g) / s[1]**0.5 for s in ((I, D), (D, I), (I, D)))
    kept = torch.zeros(E, dtype=torch.bool)
    kept[:8] = True
    return W, bias, ex, sh, kept


def _expert(w, x, weights=None):
    act = LL.swiglu_act(x, w[0], w[2], limit=10.0)
    if weights is not None:
        act = act * weights
    return act @ w[1].T, act


def _moe(x, W, bias, ex, sh, allowed=None):
    w, idx = LL.reference_route(x, W, bias, SPEC, None if allowed is None else allowed.view(1, -1).expand(x.shape[0], -1))
    y = torch.zeros(x.shape[0], D)
    for e in range(E):
        t, j = torch.where(idx == e)
        if len(t):
            y[t] += _expert(ex[e], x[t], w[t, j, None])[0]
    return y + _expert(sh, x)[0], w, idx


def _batch(x, W, bias, ex, sh, kept, C, act_experts=()):
    cand = LL.topc_candidates(x, W, bias, kept, C, SPEC)
    b = LL.LayerBatch.empty(x, cand, I, act_experts, dtype=torch.float32)
    for e in range(E):
        t, c = b.rows_for(e)
        if len(t):
            out, act = _expert(ex[e], x[t])
            b.put(e, t, c, out, act if e in b.act_experts else None)
    so, sa = _expert(sh, x)
    b.shared_out, b.shared_act = so, sa
    b.shared_g, b.shared_u, b.shared_w2, b.swiglu_limit = x @ sh[0].T, x @ sh[2].T, sh[1].float(), 10.0
    b.target = _moe(x, W, bias, ex, sh)[0]
    return b


def test_zero_adapter_route_is_bit_identical_to_masked_reference():
    W, bias, _ex, _sh, kept = _layer()
    x = torch.randn(64, D)
    ad = LL.LayerAdapter(kept, D, I, LL.AdapterConfig(router=True, router_rank=4, shared_rank=2, expert_rank=2,
                                                       expert_ids=(0, 1)))
    w0, i0 = LL.reference_route(x, W, bias, SPEC, kept.view(1, -1).expand(64, -1))
    w1, i1 = ad.route(x, W, bias, SPEC)
    assert torch.equal(i0, i1) and torch.equal(w0, w1)
    assert bool(kept[i1].all())


def test_student_without_adapter_equals_pruned_moe_when_all_kept_are_candidates():
    W, bias, ex, sh, kept = _layer()
    x = torch.randn(40, D)
    b = _batch(x, W, bias, ex, sh, kept, C=8)
    y, hard = LL.student_output(None, b, W, bias, SPEC, grad=False)
    ref = _moe(x, W, bias, ex, sh, allowed=kept)[0]
    assert torch.allclose(y, ref, atol=1e-5, rtol=1e-5)
    assert hard.sum(-1).eq(K).all()


def test_ste_forward_equals_hard_forward():
    W, bias, ex, sh, kept = _layer()
    x = torch.randn(30, D)
    b = _batch(x, W, bias, ex, sh, kept, C=6)
    ad = LL.LayerAdapter(kept, D, I, LL.AdapterConfig(router=True, router_rank=None))
    with torch.no_grad():
        ad.db.normal_(0, 0.1)
        ad.dW.normal_(0, 0.05)
    y1, _ = LL.student_output(ad, b, W, bias, SPEC, grad=True)
    y2, _ = LL.student_output(ad, b, W, bias, SPEC, grad=False)
    assert torch.allclose(y1, y2, atol=1e-6)


def test_pair_activations_land_on_the_right_pairs():
    W, bias, ex, sh, kept = _layer()
    x = torch.randn(25, D)
    b = _batch(x, W, bias, ex, sh, kept, C=6, act_experts=(0, 3))
    for p in range(len(b.pair_t)):
        e = int(b.cand[b.pair_t[p], b.pair_c[p]])
        assert e in (0, 3)
        ref = _expert(ex[e], x[b.pair_t[p]:b.pair_t[p] + 1])[1][0]
        assert torch.allclose(b.pair_act[p], ref, atol=1e-6)


@pytest.mark.parametrize("cfg", [
    LL.AdapterConfig(router=True, router_rank=None),
    LL.AdapterConfig(router=True, router_rank=4),
    LL.AdapterConfig(router=True, router_rank=4, shared_rank=4),
    LL.AdapterConfig(router=True, router_rank=4, shared_rank=4, shared_full=True),
    LL.AdapterConfig(router=True, router_rank=4, expert_rank=4, expert_ids=(0, 1, 2, 3)),
])
def test_training_lowers_heldout_nmse_and_deployment_matches_student(cfg):
    torch.manual_seed(0)
    W, bias, ex, sh, kept = _layer()
    x = torch.randn(600, D)
    b = _batch(x, W, bias, ex, sh, kept, C=6, act_experts=cfg.expert_ids)
    tr, ho = torch.arange(0, 450), torch.arange(450, 600)
    ad = LL.LayerAdapter(kept, D, I, cfg)
    log = LL.train_layer(ad, b, W, bias, SPEC, tr, ho, LL.TrainConfig(steps=150, lr_router=1e-2, lr_bias=1e-2,
                                                                      lr_lora=1e-2, eval_every=5, patience=10))
    assert log["after"]["hold"] < log["before"]["hold"]
    assert log["after"]["train"] < log["before"]["train"]
    # deployment: adapted route over all kept experts + explicit expert compute with LoRA deltas
    w, idx = ad.route(x[ho], W, bias, SPEC)
    assert bool(kept[idx].all())
    y = torch.zeros(len(ho), D)
    for e in range(E):
        t, j = torch.where(idx == e)
        if len(t):
            out, act = _expert(ex[e], x[ho][t])
            d = ad.expert_delta(e, act)
            y[t] += w[t, j, None] * (out + (0 if d is None else d))
    so, sa = _expert(sh, x[ho])
    if ad.A1 is not None:
        ds = ad.shared_delta_full(x[ho], x[ho] @ sh[0].T, x[ho] @ sh[2].T, sh[1].float(), 10.0)
    else:
        ds = ad.shared_delta(sa)
    y += so + (0 if ds is None else ds)
    esc = (~(idx.unsqueeze(-1) == b.cand[ho].unsqueeze(1)).any(-1)).any(-1)
    ys, _ = LL.student_output(ad, b, W, bias, SPEC, ho, grad=False)
    ok = ~esc
    assert torch.allclose(y[ok], ys[ok].detach(), atol=1e-4, rtol=1e-4)
    assert LL.candidate_escape(idx, b.cand[ho]) == pytest.approx(float(esc.float().mean()))


def test_most_loaded_and_name():
    cand = torch.tensor([[3, 1, 2], [3, 2, 1], [1, 3, 2]])
    assert LL.most_loaded(cand, 1, torch.arange(3), 2) == [3, 1]
    assert LL.AdapterConfig(router=True, router_rank=8, shared_rank=16).name() == "routerr8+b+sharedLoRA16"


@pytest.mark.parametrize("cfg", [
    LL.AdapterConfig(router=True, router_rank=4),
    LL.AdapterConfig(router=True, router_rank=4, shared_rank=3),
    LL.AdapterConfig(router=True, router_rank=4, shared_rank=3, shared_full=True),
    LL.AdapterConfig(router=True, router_rank=4, expert_rank=3, expert_ids=(0, 2)),
])
def test_gram_loss_equals_direct_nmse(cfg):
    W, bias, ex, sh, kept = _layer(1)
    x = torch.randn(70, D)
    b = _batch(x, W, bias, ex, sh, kept, C=6, act_experts=cfg.expert_ids)
    b.row_w = torch.rand(70) + 0.5
    ad = LL.LayerAdapter(kept, D, I, cfg)
    with torch.no_grad():
        for p in ad.parameters():
            p.add_(torch.randn_like(p) * 0.05)
    LL.prepare(b, W, bias, SPEC, ad.kept_ids)
    rows = torch.arange(5, 60)
    loss, hard = LL.batch_loss(ad, b, rows, W, bias, SPEC, grad=False)
    y, hard2 = LL.student_output(ad, b, W, bias, SPEC, rows, grad=False)
    ref = LL.nmse(y, b.target[rows], b.row_w[rows])
    assert torch.equal(hard, hard2)
    assert float(loss) == pytest.approx(float(ref), rel=1e-5, abs=1e-7)
    # gradients agree too (STE path)
    l1, _ = LL.batch_loss(ad, b, rows, W, bias, SPEC, grad=True)
    g1 = torch.autograd.grad(l1, [p for p in ad.parameters()], allow_unused=True)
    y2, _ = LL.student_output(ad, b, W, bias, SPEC, rows, grad=True)
    l2 = LL.nmse(y2, b.target[rows], b.row_w[rows])
    g2 = torch.autograd.grad(l2, [p for p in ad.parameters()], allow_unused=True)
    for a_, b_ in zip(g1, g2, strict=True):
        if a_ is None:
            assert b_ is None or float(b_.abs().max()) == 0
        else:
            assert torch.allclose(a_.float(), b_.float(), rtol=1e-3, atol=1e-6)


def test_auto_scale_training_keeps_identity_at_init_and_improves():
    torch.manual_seed(0)
    W, bias, ex, sh, kept = _layer(2)
    x = torch.randn(500, D)
    cfg = LL.AdapterConfig(router=True, router_rank=4, shared_rank=4)
    b = _batch(x, W, bias, ex, sh, kept, C=6)
    tr, ho = torch.arange(0, 380), torch.arange(380, 500)
    ad = LL.LayerAdapter(kept, D, I, cfg)
    log = LL.train_layer(ad, b, W, bias, SPEC, tr, ho, LL.TrainConfig(steps=120, lr_router=0.05, lr_bias=0.05,
                                                                      lr_lora=0.05, ste_temp=1.0, auto_scale=True,
                                                                      eval_every=5, patience=10, batch_rows=128))
    assert log["scale"]["gap"] > 0 and log["scale"]["res_rms"] > 0
    assert log["after"]["hold"] < log["before"]["hold"]
    if log["best_step"] == 0:  # restored init state must reproduce the unadapted layer exactly
        assert log["after"]["hold"] == pytest.approx(log["before"]["hold"], rel=1e-9)


def test_fp32_under_bf16_default_dtype():
    """The streamed V4.1 driver sets torch's default dtype to bf16; the adapter and caches must stay fp32."""
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        kept = _layer()[4]
        ad = LL.LayerAdapter(kept, D, I, LL.AdapterConfig(router=True, router_rank=4, shared_rank=2, expert_rank=2,
                                                           expert_ids=(0,)))
        assert all(p.dtype == torch.float32 for p in ad.parameters())
        b = LL.LayerBatch.empty(torch.randn(5, D), torch.zeros(5, 3, dtype=torch.long), I)
        assert b.target.dtype == b.shared_out.dtype == b.row_w.dtype == torch.float32
    finally:
        torch.set_default_dtype(old)


def test_full_shared_lora_matches_modified_shared_expert_and_learns():
    torch.manual_seed(0)
    W, bias, ex, sh, kept = _layer(4)
    x = torch.randn(800, D)
    cfg = LL.AdapterConfig(router=False, shared_rank=4, shared_full=True)
    ad = LL.LayerAdapter(kept, D, I, cfg)
    with torch.no_grad():
        for p in (ad.B1, ad.B3, ad.Bs):
            p.normal_(0, 0.1)
    # delta equals the output change of an explicitly modified shared expert
    w1 = sh[0] + ad.B1 @ ad.A1
    w3 = sh[2] + ad.B3 @ ad.A3
    a1 = LL.swiglu_act(x, w1, w3, 10.0)
    ref = a1 @ sh[1].T + a1 @ ad.As.T @ ad.Bs.T - _expert(sh, x)[0]
    got = ad.shared_delta_full(x, x @ sh[0].T, x @ sh[2].T, sh[1].float(), 10.0)
    assert torch.allclose(got, ref.detach(), atol=1e-4, rtol=1e-4)
    # a target produced by a modified shared expert is learnable
    b = _batch(x, W, bias, ex, sh, kept, C=6)
    b.target = b.target + ref.detach()
    ad2 = LL.LayerAdapter(kept, D, I, cfg)
    log = LL.train_layer(ad2, b, W, bias, SPEC, torch.arange(600), torch.arange(600, 800),
                         LL.TrainConfig(steps=150, lr_lora=0.05, auto_scale=True, ste_temp=1.0, eval_every=5, patience=10,
                                        batch_rows=200))
    assert log["after"]["hold"] < 0.8 * log["before"]["hold"]


@pytest.mark.parametrize("which", ["expert", "shared"])
def test_lora_learns_in_small_error_regime(which):
    """LoRA learning rates must scale with the error, not the output (checked with a small synthetic error)."""
    torch.manual_seed(0)
    W, bias, ex, sh, kept = _layer(5)
    x = torch.randn(1000, D)
    b = _batch(x, W, bias, ex, sh, kept, C=6, act_experts=(0, 1, 2, 3))
    # replace the target by the pruned output plus a small learnable perturbation
    y0, _ = LL.student_output(None, b, W, bias, SPEC, None, grad=False)
    if which == "expert":
        cfg = LL.AdapterConfig(router=False, expert_rank=4, expert_ids=(0, 1, 2, 3))
        ref = LL.LayerAdapter(kept, D, I, cfg)
        with torch.no_grad():
            ref.Be.normal_(0, 1.0)
    else:
        cfg = LL.AdapterConfig(router=False, shared_rank=4, shared_full=True)
        ref = LL.LayerAdapter(kept, D, I, cfg)
        with torch.no_grad():
            ref.Bs.normal_(0, 1.0)
    with torch.no_grad():
        yr, _ = LL.student_output(ref, b, W, bias, SPEC, None, grad=False)
        d = yr - y0
        b.target = y0 + d * (0.1 * y0.norm() / d.norm())  # small synthetic error
    ad = LL.LayerAdapter(kept, D, I, cfg)
    log = LL.train_layer(ad, b, W, bias, SPEC, torch.arange(750), torch.arange(750, 1000),
                         LL.TrainConfig(steps=150, lr_lora=0.02, auto_scale=True, ste_temp=1.0, eval_every=10,
                                        patience=4, batch_rows=256))
    assert 0.003 < log["before"]["hold"] < 0.03
    assert log["after"]["hold"] < 0.5 * log["before"]["hold"], log["after"]


def test_two_stage_route_matches_training_selection():
    torch.manual_seed(0)
    W, bias, ex, sh, kept = _layer(6)
    x = torch.randn(300, D)
    b = _batch(x, W, bias, ex, sh, kept, C=6)
    ad = LL.LayerAdapter(kept, D, I, LL.AdapterConfig(router=True, router_rank=4))
    with torch.no_grad():
        ad.db.normal_(0, 0.5)
        ad.U.normal_(0, 0.5)
    _, hard = LL.student_output(ad, b, W, bias, SPEC, None, grad=False)
    sel_train = torch.where(hard, b.cand, torch.full_like(b.cand, -1)).sort(-1).values[:, -K:]
    _w, idx = ad.route(x, W, bias, SPEC, cand_C=6)
    assert torch.equal(idx.sort(-1).values, sel_train)
    assert LL.candidate_escape(idx, b.cand) == 0.0
    # the unrestricted router may escape the candidates
    _, idx2 = ad.route(x, W, bias, SPEC)
    assert LL.candidate_escape(idx2, b.cand) >= 0.0
