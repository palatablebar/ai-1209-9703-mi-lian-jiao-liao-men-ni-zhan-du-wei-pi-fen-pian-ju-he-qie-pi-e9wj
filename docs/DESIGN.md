# Architecture Design

## System Overview

`mooney_mix_align` processes Banbury internal mixer cycle telemetry (rotor torque, chamber temperature, Mooney ML(1+4) viscosity, and T5 scorch time) to maintain cut-batch-invariant viscosity drift correction coefficients across compounding lines and shards.

## Package Topology (Strict DAG)

- `mix_snapshot_wal`: SQLite WAL persistence for versioned compounding policies, checkpoints, idempotent commits, quarantined batches, and audit ledger rows.
- `banbury_chunk_in`: Cycle telemetry validation, canonical ordering, cutoff-window filtering, and micro-batch splitting.
- `compound_slot_mask`: Policy-versioned feature centering/scaling, sentinel missing cleanup, and zero-contribution padding slot masking.
- `rotor_exact_merge`: Scaled fixed-point integer exact accumulator (`1e-9` quantum) and centered normal-equation reduction across micro-batches and shards.
- `viscosity_lr_step`: Bounded-norm regularized coefficient step with versioned learning-rate decay.
- `scorch_guard_gate`: Policy version verification, scorch-time excursion gating, long-tail compound preservation, and batch retraction isolation.
- `mooney_audit_diff`: Pre/post batch residual reconciliation, parity digest computation, and quarantine audit logging.
- `mix_parity_runner`: Five-way equivalence verification (single-item, micro-batch, full-batch, shuffled, sharded), linear-time memory benchmark, and fault replay harness.

## Version Propagation and Rollback Isolation

`mix_snapshot_wal` owns the active `RecipePolicy` version and optimistic revision counter (`rev`). Downstream stages (`compound_slot_mask`, `rotor_exact_merge`, `viscosity_lr_step`) bind every calculation to the active policy snapshot. `scorch_guard_gate` rejects or quarantines late/stale batches carrying superseded policy versions, and `mooney_audit_diff` records reconciliation summaries. Rolling back to an earlier policy version marks post-target checkpoints as `ROLLED_BACK` and isolates affected batches from future merges.
