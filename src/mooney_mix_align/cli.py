"""Command-line interface for mooney_mix_align."""

import argparse
import json
from dataclasses import asdict
from typing import Sequence

from .http_api import build_server
from .mix_parity_runner.service import (
    generate_banbury_corpus,
    process_mix_batch,
    run_fault_replay,
    run_five_way_parity,
    run_linear_bench,
)
from .mix_snapshot_wal.service import MixSnapshotWal
from .mix_snapshot_wal.contracts import RecipePolicy
from .recipe_shadow_gate import (
    ShadowBudget,
    ShadowTrialStore,
    report_to_dict,
    run_concurrent_ingest,
)


def run_demo(db_path: str = ":memory:") -> dict:
    wal = MixSnapshotWal(db_path)
    policy = wal.get_active_policy()
    corpus = generate_banbury_corpus(120, policy_version=policy.version_id, batch_id="demo-mix-01")
    parity = run_five_way_parity(corpus, policy, chunk_size=16)
    snap = process_mix_batch(wal, "demo-mix-01", corpus, chunk_size=24)
    wal.close()
    return {
        "demo": "mooney_mix_align",
        "policy_version": policy.version_id,
        "five_way_parity": asdict(parity),
        "batch_summary": asdict(snap.summary),
    }


def run_shadow_demo() -> dict:
    """End-to-end shadow trial: parallel trucks, out-of-order replay, gate."""
    wal = MixSnapshotWal(":memory:")
    incumbent = wal.get_active_policy()
    candidate = RecipePolicy(
        version_id=incumbent.version_id + 1,
        rubber_grade=incumbent.rubber_grade,
        torque_center=120.0,
        torque_scale=0.01,
        temp_ref_c=110.0,
        temp_scale=25.0,
        viscosity_bias=61.5,
        lr_decay=0.95,
        max_grad_norm=1.0,
        scorch_max_delta=4.0,
    )
    # Generous quota so the standard-library pipeline always fits the demo box.
    budget = ShadowBudget(
        benchmark_items=1000,
        max_elapsed_ms=4000.0,
        max_peak_memory_kib=256_000.0,
        max_misjudge_rate=0.02,
        min_trial_batches=3,
        confidence_margin=0.005,
    )
    store = ShadowTrialStore(
        trial_id="shadow-demo-v2",
        incumbent=incumbent,
        candidate=candidate,
        budget=budget,
    )
    batches: list[tuple[str, list[dict]]] = []
    for idx in range(4):
        batch_id = f"shadow-batch-{idx}"
        corpus = generate_banbury_corpus(
            48, policy_version=incumbent.version_id, batch_id=batch_id, seed=100 + idx
        )
        batches.append((batch_id, corpus))

    # Trucks report concurrently and in shuffled arrival order.
    shuffled = list(reversed(batches))
    concurrent_report = report_to_dict(run_concurrent_ingest(store, shuffled))

    # Determinism check: replay the same set in canonical order on a fresh trial.
    ordered_store = ShadowTrialStore(
        trial_id="shadow-demo-v2-ordered",
        incumbent=incumbent,
        candidate=candidate,
        budget=budget,
    )
    for batch_id, records in batches:
        ordered_store.ingest_batch(batch_id, records)
    ordered_report = ordered_store.get_report()

    digests_concurrent = [b["parity_digest"] for b in concurrent_report["batches"]]
    digests_ordered = [b.parity_digest for b in ordered_report.batches]
    order_invariant = digests_concurrent == digests_ordered

    benchmark_corpus = generate_banbury_corpus(
        budget.benchmark_items, policy_version=candidate.version_id, batch_id="shadow-bench"
    )
    benchmark = store.measure_shadow_pipeline(benchmark_corpus)
    gate = store.evaluate_gate()

    ledger_before = wal.count_checkpoints()
    audit_before = len(wal.list_audit(limit=500))
    report = store.get_report()
    ledger_after = wal.count_checkpoints()
    audit_after = len(wal.list_audit(limit=500))
    wal.close()

    return {
        "demo": "recipe_shadow_gate",
        "trial_id": store.trial_id,
        "state": store.state,
        "order_invariant": order_invariant,
        "batch_count": report.batch_count,
        "discordant_batches": report.discordant_batches,
        "misjudge_rate": report.misjudge_rate,
        "mse_improvement_rate": report.mse_improvement_rate,
        "benchmark": {
            "items": benchmark.items,
            "elapsed_ms": benchmark.elapsed_ms,
            "peak_memory_kib": benchmark.peak_memory_kib,
            "within_budget": benchmark.within_budget,
        },
        "gate": {
            "decision": gate.decision,
            "reason": gate.reason,
            "limits_ok": gate.limits_ok,
        },
        "formal_ledger_untouched": ledger_before == ledger_after and audit_before == audit_after,
        "verdicts": [
            {
                "batch_id": b.batch_id,
                "incumbent": b.incumbent_verdict,
                "candidate": b.candidate_verdict,
            }
            for b in report.batches
        ],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mooney_mix_align",
        description="Banbury mixer rotor torque & Mooney viscosity alignment CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run end-to-end Banbury alignment diagnostic demo")
    p_demo.add_argument("--db", default=":memory:", help="SQLite WAL path")

    sub.add_parser("shadow", help="Run shadow recipe trial demo (dry-run + gate decision)")

    p_bench = sub.add_parser("bench", help="Run linear throughput and tracemalloc memory benchmark")
    p_bench.add_argument("--items", type=int, default=1500, help="Number of telemetry samples")
    p_bench.add_argument("--batch-size", type=int, default=50, help="Micro-batch chunk size")

    sub.add_parser("fault-replay", aliases=["fuzz"], help="Replay extreme numerical and rollback faults")

    p_serve = sub.add_parser("serve", help="Start standard-library ThreadingHTTPServer")
    p_serve.add_argument("--host", default="0.0.0.0", help="Bind host")
    p_serve.add_argument("--port", type=int, default=8000, help="Bind port")
    p_serve.add_argument("--db", default=None, help="SQLite WAL database path")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "demo":
        print(json.dumps(run_demo(db_path=args.db), indent=2))
        return 0

    if args.command == "shadow":
        print(json.dumps(run_shadow_demo(), indent=2))
        return 0

    if args.command == "bench":
        report = run_linear_bench(items=args.items, batch_size=args.batch_size)
        print(json.dumps(asdict(report), indent=2))
        return 0 if report.linear_ok else 1

    if args.command in {"fault-replay", "fuzz"}:
        result = run_fault_replay()
        print(json.dumps(result, indent=2))
        ok = (
            result["offset_parity_passed"]
            and result["stale_batch_quarantined"]
            and result["optimistic_lock_caught"]
            and result["restored_policy_version"] == 1
        )
        return 0 if ok else 1

    if args.command == "serve":
        server, app = build_server(host=args.host, port=args.port, db_path=args.db)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            app.wal.close()
        return 0

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
