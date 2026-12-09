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

## CLI Subcommands

- `demo`: Executes a realistic multi-grade Banbury alignment run and prints diagnostic JSON.
- `bench --items N --batch-size B`: Runs linear scalability and `tracemalloc` peak-memory check.
- `fault-replay` (alias `fuzz`): Replays extreme offsets, scale shifts, sentinel values, zero-variance batches, padding slots, and policy rollbacks.
- `serve --host H --port P`: Starts the `ThreadingHTTPServer` API daemon.
