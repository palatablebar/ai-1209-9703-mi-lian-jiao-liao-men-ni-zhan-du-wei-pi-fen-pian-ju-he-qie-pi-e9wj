"""Five-way numerical parity verifier, pipeline orchestrator, and O(N) benchmark."""

from .contracts import FiveWayParityReport, LinearBenchReport, ParityModeResult
from .service import (
    generate_banbury_corpus,
    process_mix_batch,
    run_fault_replay,
    run_five_way_parity,
    run_linear_bench,
)

__all__ = [
    "FiveWayParityReport",
    "LinearBenchReport",
    "ParityModeResult",
    "generate_banbury_corpus",
    "process_mix_batch",
    "run_fault_replay",
    "run_five_way_parity",
    "run_linear_bench",
]
