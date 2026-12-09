"""Data contracts for 5-way parity verification, linear bench, and fault replay."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ParityModeResult:
    mode: str
    sample_count: int
    torque_coeff: float
    temp_coeff: float
    intercept_bias: float
    parity_digest: str


@dataclass(frozen=True, slots=True)
class FiveWayParityReport:
    passed: bool
    max_coeff_diff: float
    modes: tuple[ParityModeResult, ...]


@dataclass(frozen=True, slots=True)
class LinearBenchReport:
    items: int
    batch_size: int
    elapsed_ms: float
    throughput_items_per_sec: float
    peak_memory_kib: float
    quarter_elapsed_ms: float
    scaling_ratio: float
    linear_ok: bool
