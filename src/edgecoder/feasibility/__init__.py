"""Hardware-aware feasibility model for MoE inference.

Everything here is an *analytical estimate* (roofline-style). Outputs must never be reported as
measured performance. Parameters that are assumptions rather than verified facts are flagged in the
YAML specs (`verified: false`) and should be calibrated against real measurements as they arrive.
"""

from edgecoder.feasibility.perf import (
    DecodeResult,
    SpecDecode,
    decode_step,
    expected_acceptance_length,
    expected_union,
    memory_plan,
    prefill_time_s,
)
from edgecoder.feasibility.specs import HardwareSpec, MoESpec, PrecisionProfile, load_hardware, load_model

__all__ = [
    "DecodeResult",
    "HardwareSpec",
    "MoESpec",
    "PrecisionProfile",
    "SpecDecode",
    "decode_step",
    "expected_acceptance_length",
    "expected_union",
    "load_hardware",
    "load_model",
    "memory_plan",
    "prefill_time_s",
]
