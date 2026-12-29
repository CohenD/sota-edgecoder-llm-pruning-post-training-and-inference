import math
from pathlib import Path

import numpy as np
import pytest

from edgecoder.feasibility import (
    SpecDecode,
    decode_step,
    expected_acceptance_length,
    load_hardware,
    load_model,
    memory_plan,
    prefill_time_s,
)
from edgecoder.feasibility.perf import effective_tokens, expected_union, selection_probs

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def flagship():
    return load_model("deepseek_v41_flash_1214")


@pytest.fixture(scope="module")
def hw():
    return load_hardware("mac_studio_m3_ultra_512gb")


def test_selection_probs_properties():
    for s in (0.0, 0.8, 1.5, 3.0):
        p = selection_probs(384, 6, s)
        assert math.isclose(p.sum(), 6.0, rel_tol=1e-9)
        assert (p <= 1.0 + 1e-12).all()
    assert np.allclose(selection_probs(10, 2, 0.0), 0.2)


def test_union_limits():
    p = selection_probs(384, 6)
    assert math.isclose(expected_union(p, 1), 6.0, rel_tol=1e-9)
    assert expected_union(p, 10_000) > 383.9
    # uniform routing: verifying 6 tokens touches ~35 distinct experts per layer
    assert 34 < expected_union(p, 6) < 36
    assert effective_tokens(1, 6, locality=1.0) == 1.0


def test_acceptance_length():
    assert expected_acceptance_length(1.0, 5) == 5
    assert math.isclose(expected_acceptance_length(0.5, 3), 0.5 + 0.25 + 0.125)


def test_flagship_spec_matches_known_counts(flagship):
    m, _ = flagship
    assert m.n_routed == 384 and m.top_k == 6 and m.n_layers == 40
    assert m.expert_native_bytes == pytest.approx(18_800_640, rel=1e-6)
    routed = m.n_layers * m.n_routed * m.expert_params
    assert routed == pytest.approx(543.58e9, rel=1e-3)
    # ~16.1B active params/token incl. lm_head
    assert m.active_params_per_token() == pytest.approx(16.13e9, rel=1e-2)


def test_spec_matches_inventory_if_available(flagship):
    inv_path = ROOT / "artifacts" / "dsv41_1214_inventory.json"
    if not inv_path.exists():
        pytest.skip("inventory artifact not generated in this checkout")
    from edgecoder.arch.inventory import Inventory

    m, _ = flagship
    s = Inventory.load(inv_path).summary()
    assert s["bytes_by_category"]["routed_experts"] == pytest.approx(
        m.n_layers * m.n_routed * m.expert_native_bytes, rel=1e-6
    )
    assert s["bytes_by_category"]["engram_tables"] == pytest.approx(m.engram.table_bytes, rel=1e-4)


def test_decode_dense_dominates_at_batch1(flagship, hw):
    m, profs = flagship
    r = decode_step(m, hw, profs["native"], context=16384)
    assert r.bytes_dense > r.bytes_experts  # batch-1 byte decomposition from the checkpoint inventory
    r3 = decode_step(m, hw, profs["native"], context=16384, top_k=3)
    assert r3.bytes_experts == pytest.approx(r.bytes_experts / 2, rel=1e-6)
    assert r3.bytes_dense == r.bytes_dense


def test_context_scaling_is_mild(flagship, hw):
    m, profs = flagship
    short = decode_step(m, hw, profs["native"], context=16384)
    long = decode_step(m, hw, profs["native"], context=524288)
    assert long.bytes_kv > short.bytes_kv
    assert long.tok_s_per_seq > 0.9 * short.tok_s_per_seq


def test_spec_union_and_locality(flagship, hw):
    m, profs = flagship
    base = decode_step(m, hw, profs["native"], context=16384)
    spec_uniform = decode_step(m, hw, profs["native"], spec=SpecDecode(5, alpha=0.8))
    spec_local = decode_step(m, hw, profs["native"], spec=SpecDecode(5, alpha=0.8), locality=0.8)
    assert spec_uniform.bytes_experts > 5 * base.bytes_experts
    assert spec_local.bytes_experts < spec_uniform.bytes_experts
    assert spec_local.tok_s_per_seq > spec_uniform.tok_s_per_seq


def test_ssd_offload_is_slow(flagship, hw):
    m, profs = flagship
    resident = decode_step(m, hw, profs["native"])
    offload = decode_step(m, hw, profs["native"], resident_per_layer=230, miss_policy="ssd")
    assert offload.tok_s_per_seq < 0.5 * resident.tok_s_per_seq


def test_memory_plan(flagship, hw):
    m, profs = flagship
    mp = memory_plan(m, hw, profs["native"], engram_ram_gb=0, context=524288)
    assert mp["kv_bytes_per_token"] == pytest.approx(890.0)
    assert mp["parts_gib"]["routed_experts"] == pytest.approx(268.95, rel=1e-3)
    full = memory_plan(m, hw, profs["native"])
    assert full["parts_gib"]["engram_tables"] > 180


def test_prefill_is_compute_bound(flagship, hw):
    m, profs = flagship
    r = prefill_time_s(m, hw, profs["native"], 131072)
    assert r["t_compute_s"] > r["t_mem_s"]
