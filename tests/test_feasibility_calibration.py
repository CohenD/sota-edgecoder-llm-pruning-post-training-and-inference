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
