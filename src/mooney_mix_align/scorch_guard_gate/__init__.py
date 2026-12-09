"""Cross-batch parity and scorch-time anomaly gate with outlier isolation."""

from .contracts import ScorchExcursionStats, ScorchGateVerdict
from .service import (
    compute_scorch_stats,
    evaluate_scorch_gate,
    verify_cross_batch_parity,
)

__all__ = [
    "ScorchExcursionStats",
    "ScorchGateVerdict",
    "compute_scorch_stats",
    "evaluate_scorch_gate",
    "verify_cross_batch_parity",
]
