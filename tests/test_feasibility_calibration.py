"""The analytical model must stay consistent with the (third-party) measurements it is calibrated on.

These are sanity bounds, not validation: the calibration points are community reports we have not
reproduced. When our own measurements exist, replace them here.
"""

import dataclasses

import pytest

from edgecoder.feasibility import SpecDecode, decode_step, load_hardware, load_model


@pytest.fixture(scope="module")
def setup():
    m, profs = load_model("deepseek_v41_flash_1214")
    hw = load_hardware("mac_studio_m5_ultra_256gb")
    # botdevhq 1214 build: routed experts ~2.88 bpw (gs128), dense ("spine") untouched
    prec = dataclasses.replace(profs["native"], name="botdevhq_2.88", expert_bits=2.88)
    return m, hw, prec


def test_plain_decode_matches_reported_67_tok_s(setup):
    m, hw, prec = setup
    r = decode_step(m, hw, prec, context=4096)
    assert r.tok_s_per_seq == pytest.approx(67.4, rel=0.15)


def test_dspark_range_is_plausible(setup):
    """Reported DSpark codegen 96-128 tok/s. Our model should bracket it for plausible
    acceptance/locality, and must NOT predict it with independent (locality=0) routing at modest alpha."""
    m, hw, prec = setup
    lo = decode_step(m, hw, prec, context=4096, spec=SpecDecode(5, alpha=0.7), locality=0.0)
    hi = decode_step(m, hw, prec, context=4096, spec=SpecDecode(5, alpha=0.9), locality=0.5)
    assert lo.tok_s_per_seq < 96
    assert hi.tok_s_per_seq > 96


# ---- calibration points added 2026-12-17 (third-party, public, not reproduced by us) -----------------
# botdevhq/DeepSeek-V4.1-Flash-1214-MLX-256GB model card (stock mlx-serve v26.12.4, M5 Ultra 256 GB,
# ~2.88 bpw experts, short prompts): DSpark codegen 96.4-127.6 tok/s at 1.90-2.06 accepted drafts per
# round, so one draft+verify round takes (1 + acc) / tok_s = 22.7-31.7 ms. Concurrency (DSpark on,
# 256-token code replies, steady aggregate): c=4 184.3 (stock) / 226.7 (botdevhq fork) tok/s; c=8 190.6
# (stock) / 288.0 (fork) tok/s.
DSPARK_ACC_CODEGEN = 1.98
DSPARK_ROUND_MS = (22.7, 31.7)


def test_dspark_round_time_matches_public_acceptance(setup):
    """Given the *published* acceptance, the modelled round time must land in the published bracket
    (15% slack). This separates round cost from acceptance, which test_dspark_range_is_plausible cannot."""
    m, hw, prec = setup
    r = decode_step(m, hw, prec, context=4096, spec=SpecDecode(5, mean_accepted=DSPARK_ACC_CODEGEN), locality=0.3)
    assert 0.85 * DSPARK_ROUND_MS[0] <= r.t_step_ms <= 1.15 * DSPARK_ROUND_MS[1]
    assert 0.85 * 96.4 <= r.tok_s_per_seq <= 1.15 * 127.6


@pytest.mark.parametrize("n_seqs,lo,hi", [(4, 184.3, 226.7), (8, 190.6, 288.0)])
def test_concurrent_dspark_aggregate_within_public_range(setup, n_seqs, lo, hi):
    """Aggregate DSpark decode across independent streams, within 30% of the stock..fork range."""
    m, hw, prec = setup
    r = decode_step(m, hw, prec, n_seqs=n_seqs, context=4096,
                    spec=SpecDecode(5, mean_accepted=DSPARK_ACC_CODEGEN), locality=0.3)
    assert 0.7 * lo <= r.tok_s_aggregate <= 1.3 * hi


def test_effective_bandwidth_within_public_llamacpp_bounds():
    """llama.cpp Apple-silicon table (github.com/ggml-org/llama.cpp/discussions/4167, build c1d0e7a),
    M5 Ultra 80-core, Llama-2-7B tg128: Q4_0 (3.56 GiB) 179.10 tok/s, F16 (12.55 GiB) 73.60 tok/s. The naive
    realised bandwidth of the slowest format and the marginal bandwidth of a bytes/BW + t0 fit bound the
    calibrated effective bandwidth from below and above."""
    hw = load_hardware("mac_studio_m5_ultra_256gb")
    gib = 2**30
    naive_q4 = 3.56 * gib * 179.10
    t_f16, t_q4 = 1 / 73.60, 1 / 179.10
    marginal = (12.55 - 3.56) * gib / (t_f16 - t_q4)
    assert naive_q4 <= hw.eff_bw <= marginal


def test_known_gap_long_context_decode_is_optimistic(setup):
    """Characterisation of a KNOWN GAP, not a validation. The only public ~1M decode sample
    (github.com/mmizutani/deepseek-v41-flash-mlx-m5-ultra, TensorFold, M5 Ultra 256 GB, drafts on) is
    46.3 tok/s at 1,007,442 tokens against 70.7 (prose) - 104.9 (code) tok/s on short prompts: ratio
    0.44-0.65. The analytical model predicts almost no slowdown (idealised indexer). If this test fails,
    the long-context attention model changed: re-derive its calibration before quoting any long-context
    number."""
    m, hw, prec = setup
    spec = SpecDecode(5, mean_accepted=DSPARK_ACC_CODEGEN)
    short = decode_step(m, hw, prec, context=4096, spec=spec, locality=0.3).tok_s_per_seq
    deep = decode_step(m, hw, prec, context=1_007_442, spec=spec, locality=0.3).tok_s_per_seq
    assert deep / short > 0.9  # model: ~0.99
    assert 46.3 / 104.9 < 0.7 and 46.3 / 70.7 < 0.7  # measured


def test_memory_plan_matches_public_resident_footprint(setup):
    """Memory calibration point (third-party, public, not reproduced by us): the botdevhq 1214 MLX card reports
    204.5 GiB wired at idle and 209.4 GiB peak on an M5 Ultra 256 GB with all 384 experts resident at ~2.88 bpw,
    the dense spine at native 8-bit, DSpark kept, and Engram on SSD. Weights alone must fit the idle figure, and
    the planned total (default runtime allowance) must land between idle and peak within 5%."""
    from edgecoder.feasibility.perf import memory_plan

    m, hw, prec = setup
    r = memory_plan(m, hw, prec, engram_ram_gb=0, context=4096)
    weights = r["total_gib"] - r["parts_gib"]["runtime_overhead"] - r["parts_gib"]["kv_cache"]
    assert weights <= 204.5
    assert 0.95 * 204.5 <= r["total_gib"] <= 1.05 * 209.4
