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
- `recipe_shadow_gate`: In-memory shadow (dry-run) trial that reinterprets the same raw batches under the incumbent and a candidate recipe, emits side-by-side Mooney pass/hold/quarantine verdicts, enforces a 1000-record time/peak-memory budget, and returns a PUBLISH / CONTINUE_TRIAL / RETRACT switch decision. It is a strict DAG leaf: it reads policies and reuses the upstream stages but never writes checkpoints, audit rows, quarantine entries, or idempotency commits into the formal WAL. The only WAL touchpoint is the explicit `publish_candidate` hand-off after a `PUBLISH` gate.

## Shadow Trial Isolation and Out-of-Order Determinism

`recipe_shadow_gate.ShadowTrialStore` retains raw batches in an in-memory map guarded by an `RLock` and rebuilds both policy arms through a canonical replay on every ingest: batches are ordered by their first observation timestamp (tie-broken by `batch_id`) and samples by `canonical_sort`. Replay is a pure function of the retained record set, so when multiple mixer trucks report concurrently and arrive out of order, every batch verdict, per-batch MSE, and parity digest is identical to a whole-trial ordered computation. Retransmissions replace the same `batch_id` instead of duplicating it.

Each arm (`_ArmState`) runs the same pipeline as the formal path — chunking, policy-versioned masking, fixed-point `ExactShardState` accumulation/merge, centered normal equations, bounded-norm LR step, and the scorch gate — so the shadow judgment is computed with the exact same code as production booking. Candidate-arm records are rebranded to the candidate `policy_version` before masking, while padding/sentinel/window masking still applies.

### Resource Budget and Switch Gate

`measure_shadow_pipeline` times a full two-arm replay at the configured quota scale (default 1000 records) with `tracemalloc` peak tracking. If elapsed time or peak memory exceeds `ShadowBudget`, `evaluate_gate` returns `RETRACT / BUDGET_EXCEEDED` regardless of fit quality; the trial is abandoned and the incumbent recipe keeps booking (`retract` deliberately performs no WAL writes). The gate precedence is:

1. `RETRACT / BUDGET_EXCEEDED` — quota breached.
2. `INSUFFICIENT_DATA / NOT_ENOUGH_TRIAL_BATCHES` — fewer than `min_trial_batches` observed.
3. `RETRACT / JUDGMENT_FLIP_RATE_EXCEEDED` — incumbent/candidate verdict disagreement rate above `max_misjudge_rate` (the "whole truck mis-deducted" jump risk).
4. `RETRACT / NO_MSE_IMPROVEMENT` — candidate fits no better on a clear majority of batches.
5. `CONTINUE_TRIAL / INCONCLUSIVE_NEED_MORE_BATCHES` — majority improvement is inside the confidence margin.
6. `PUBLISH / GATE_PASSED` — all checks pass; only then may `publish_candidate` switch the active policy (with optional optimistic `expected_rev`).

## Version Propagation and Rollback Isolation

`mix_snapshot_wal` owns the active `RecipePolicy` version and optimistic revision counter (`rev`). Downstream stages (`compound_slot_mask`, `rotor_exact_merge`, `viscosity_lr_step`) bind every calculation to the active policy snapshot. `scorch_guard_gate` rejects or quarantines late/stale batches carrying superseded policy versions, and `mooney_audit_diff` records reconciliation summaries. Rolling back to an earlier policy version marks post-target checkpoints as `ROLLED_BACK` and isolates affected batches from future merges.
