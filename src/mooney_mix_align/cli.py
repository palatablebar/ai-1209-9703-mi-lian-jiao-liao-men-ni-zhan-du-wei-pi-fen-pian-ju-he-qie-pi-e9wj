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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mooney_mix_align",
        description="Banbury mixer rotor torque & Mooney viscosity alignment CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run end-to-end Banbury alignment diagnostic demo")
    p_demo.add_argument("--db", default=":memory:", help="SQLite WAL path")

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
