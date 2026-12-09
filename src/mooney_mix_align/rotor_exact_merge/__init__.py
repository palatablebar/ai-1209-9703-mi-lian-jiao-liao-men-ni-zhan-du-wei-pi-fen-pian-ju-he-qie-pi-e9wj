"""Fixed-point scaled integer exact summation and centered normal-equation merge."""

from .contracts import CenteredNormalEquations, ExactShardState, ShardPolicyConflictError
from .service import (
    QUANTUM,
    QUANTUM_SQ,
    accumulate_slots,
    empty_shard_state,
    extract_centered_equations,
    from_checkpoint_fields,
    merge_shard_states,
    quantize_scalar,
    reduce_shard_tree,
)

__all__ = [
    "CenteredNormalEquations",
    "ExactShardState",
    "QUANTUM",
    "QUANTUM_SQ",
    "ShardPolicyConflictError",
    "accumulate_slots",
    "empty_shard_state",
    "extract_centered_equations",
    "from_checkpoint_fields",
    "merge_shard_states",
    "quantize_scalar",
    "reduce_shard_tree",
]
