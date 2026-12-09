> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# mooney_mix_align

Banbury mixer multi-compound rotor torque and Mooney viscosity micro-batch alignment service (`Python 3.11` standard library only).

## Features

- Deterministic micro-batch chunking with time-window membership enforcement (`banbury_chunk_in`).
- Compound recipe scaling, sentinel missing cleanup, and zero-contribution padding masking (`compound_slot_mask`).
- Fixed-point scaled integer exact summation and centered normal-equation shard merge (`rotor_exact_merge`).
- Bounded-norm step-wise viscosity drift coefficient update with versioned decay (`viscosity_lr_step`).
- Scorch-time outlier gate and cross-batch parity check (`scorch_guard_gate`).
- SQLite WAL recipe version store, idempotent commit ledger, and optimistic-lock rollback (`mix_snapshot_wal`).
- Pre/post reconciliation ledger and quarantine audit feed (`mooney_audit_diff`).
- Five-way equivalence verifier and linear `tracemalloc` benchmark (`mix_parity_runner`).
- Shadow recipe trial gate (`recipe_shadow_gate`): dry-run side-by-side Mooney judgments for a candidate recipe without any formal-ledger writes, order-invariant replay for concurrent out-of-order truck reports, 1000-record time/memory budget enforcement, and an automated PUBLISH / CONTINUE_TRIAL / RETRACT switch decision.

## Quick Start

```bash
PYTHONPATH=src python3 -m mooney_mix_align.cli demo
PYTHONPATH=src python3 -m mooney_mix_align.cli shadow
PYTHONPATH=src python3 -m mooney_mix_align.cli bench --items 1500 --batch-size 50
PYTHONPATH=src python3 -m mooney_mix_align.cli fault-replay
PYTHONPATH=src python3 -m mooney_mix_align.cli serve --host 0.0.0.0 --port 8000
```

## Tests

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```
