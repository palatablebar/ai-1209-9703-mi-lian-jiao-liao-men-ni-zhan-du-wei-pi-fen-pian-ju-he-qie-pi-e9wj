# Data & API Specification

## Input Telemetry Record

| Field | Type | Constraints | Description |
|---|---|---|---|
| `batch_id` | string | non-empty | Banbury mixer batch identifier |
| `shard_id` | string | non-empty | Mixer line or shard identifier |
| `rubber_grade` | string | non-empty | Compound grade code (e.g. `NR-SMR20`, `SBR-1502`) |
| `event_ts` | float | finite >= 0 | Cycle observation timestamp (seconds) |
| `window_end_ts` | float | finite >= 0 | Allowed aggregation cutoff timestamp |
| `rotor_torque_nm` | float | finite | Rotor shaft torque (N·m) |
| `chamber_temp_c` | float | finite | Mixing chamber temperature (°C) |
| `mooney_ml` | float | finite | Measured Mooney viscosity ML(1+4) |
| `scorch_t5_min` | float | finite >= 0 | Mooney scorch T5 time (minutes) |
| `policy_version` | int | >= 1 | Recipe scaling policy version |
| `is_padding` | bool | default `false` | Padding slot flag (zero contribution) |

## HTTP Endpoints

- `GET /healthz`: Liveness probe returning service status, active policy version, and checkpoint count.
- `GET /routes`: Registered endpoint inventory.
- `GET /api/v1/mooney/state`: Current active policy, drift coefficients, step index, and sample count.
- `POST /api/v1/mooney/batches`: Ingests a batch with `batch_id`, `idempotency_key`, optional `expected_rev`, and `records` list. Returns reconciliation summary or `409` on optimistic-lock conflict.
- `POST /api/v1/mooney/policies/rollback`: Rolls back active recipe policy to `target_version` with optional `expected_rev` optimistic lock check, quarantining stale checkpoints and batches.
- `GET /api/v1/mooney/audit`: Returns recent reconciliation ledger rows and quarantined batch entries.

### Shadow Trial Endpoints (dry-run, never touch the formal ledger)

- `POST /api/v1/mooney/shadow/trials`: Creates a shadow trial with `trial_id`, `candidate_policy` (full recipe parameter set, distinct `version_id`), optional `budget` and `mooney_band_ml`. The incumbent is the currently active policy. Returns `201` or `409` on duplicate trial id.
- `GET /api/v1/mooney/shadow/trials`: Lists trial ids.
- `GET /api/v1/mooney/shadow/trials/{trial_id}`: Returns the side-by-side report: per-batch incumbent/candidate verdicts (`PASS`/`HOLD`/`QUARANTINE`/`SKIP_EMPTY`), MSE delta, Mooney band, out-of-band count, and parity digest.
- `POST /api/v1/mooney/shadow/trials/{trial_id}/batches`: Ingests one truck batch (`batch_id`, `records`, optional `cutoff_ts`). Re-ingesting the same `batch_id` replaces it; concurrent/out-of-order ingests replay canonically so verdicts match whole-batch ordered computation.
- `POST /api/v1/mooney/shadow/trials/{trial_id}/benchmark`: Runs the two-arm replay at quota scale (default 1000 records, or provided `records`), returning elapsed ms, `tracemalloc` peak KiB, and `within_budget`.
- `POST /api/v1/mooney/shadow/trials/{trial_id}/gate`: Returns `PUBLISH`, `CONTINUE_TRIAL`, `RETRACT`, or `INSUFFICIENT_DATA` with the triggering reason.
- `POST /api/v1/mooney/shadow/trials/{trial_id}/publish`: Allowed only after a `PUBLISH` gate; switches the active policy via the WAL. Returns `409` otherwise.
- `POST /api/v1/mooney/shadow/trials/{trial_id}/retract`: Abandons the candidate; the incumbent policy and formal ledger remain unchanged.

## CLI Subcommands

- `demo`: Executes a realistic multi-grade Banbury alignment run and prints diagnostic JSON.
- `shadow`: Executes an end-to-end shadow recipe trial (concurrent shuffled truck ingests, order-invariance check, 1000-record budget benchmark, gate decision) and verifies the formal ledger is untouched.
- `bench --items N --batch-size B`: Runs linear scalability and `tracemalloc` peak-memory check.
- `fault-replay` (alias `fuzz`): Replays extreme offsets, scale shifts, sentinel values, zero-variance batches, padding slots, and policy rollbacks.
- `serve --host H --port P`: Starts the `ThreadingHTTPServer` API daemon.
