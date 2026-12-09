"""Integration tests for CLI commands and HTTP API routes."""

import io
import json
import threading
import unittest
import urllib.request
from contextlib import redirect_stdout

from mooney_mix_align.cli import main as cli_main
from mooney_mix_align.http_api import MooneyHttpApp, build_server
from mooney_mix_align.mix_parity_runner import generate_banbury_corpus
from mooney_mix_align.mix_snapshot_wal import MixSnapshotWal, RecipePolicy


class TestCliAndHttp(unittest.TestCase):
    def test_direct_healthz_routes_and_404(self) -> None:
        wal = MixSnapshotWal(":memory:")
        app = MooneyHttpApp(wal)

        st, body = app.dispatch("GET", "/healthz")
        self.assertEqual(st, 200)
        self.assertEqual(body["status"], "ok")

        st_r, body_r = app.dispatch("GET", "/routes")
        self.assertEqual(st_r, 200)
        paths = {r["path"] for r in body_r["routes"]}
        self.assertIn("/api/v1/mooney/batches", paths)

        st_404, body_404 = app.dispatch("GET", "/unknown/endpoint")
        self.assertEqual(st_404, 404)
        self.assertEqual(body_404["error"], "route_not_found")
        wal.close()

    def test_direct_batch_ingest_state_and_audit(self) -> None:
        wal = MixSnapshotWal(":memory:")
        app = MooneyHttpApp(wal)
        records = generate_banbury_corpus(25, policy_version=1, batch_id="http-b1")
        payload = json.dumps({"batch_id": "http-b1", "records": records, "expected_rev": 1}).encode("utf-8")

        st, res = app.dispatch("POST", "/api/v1/mooney/batches", payload)
        self.assertEqual(st, 200)
        self.assertEqual(res["summary"]["batch_id"], "http-b1")

        st_replay, res_replay = app.dispatch("POST", "/api/v1/mooney/batches", payload)
        self.assertEqual(st_replay, 200)
        self.assertTrue(res_replay["summary"]["idempotent_replay"])

        stale_payload = json.dumps({"batch_id": "http-b2", "records": records, "expected_rev": 1}).encode("utf-8")
        st_conflict, _ = app.dispatch("POST", "/api/v1/mooney/batches", stale_payload)
        self.assertEqual(st_conflict, 409)

        st_state, state = app.dispatch("GET", "/api/v1/mooney/state")
        self.assertEqual(st_state, 200)
        self.assertEqual(state["checkpoint_count"], 1)

        st_audit, audit = app.dispatch("GET", "/api/v1/mooney/audit?limit=10")
        self.assertEqual(st_audit, 200)
        self.assertGreaterEqual(audit["audit_count"], 1)
        wal.close()

    def test_direct_policy_rollback_and_errors(self) -> None:
        wal = MixSnapshotWal(":memory:")
        wal.publish_policy(RecipePolicy(2, "SBR-1502", 125.0, 0.01, 112.0, 25.0, 64.0, 0.9, 0.5, 4.0))
        app = MooneyHttpApp(wal)
        records = generate_banbury_corpus(15, policy_version=2, batch_id="http-v2")
        app.dispatch("POST", "/api/v1/mooney/batches", json.dumps({"batch_id": "http-v2", "records": records}).encode())

        rb_body = json.dumps({"target_version": 1}).encode("utf-8")
        st_rb, rb = app.dispatch("POST", "/api/v1/mooney/policies/rollback", rb_body)
        self.assertEqual(st_rb, 200)
        self.assertEqual(rb["active_policy_version"], 1)
        self.assertIn("http-v2", rb["isolated_batches"])

        st_miss, _ = app.dispatch("POST", "/api/v1/mooney/policies/rollback", json.dumps({"target_version": 99}).encode())
        self.assertEqual(st_miss, 404)
        wal.close()

    def test_direct_bad_batch_payload_returns_400(self) -> None:
        wal = MixSnapshotWal(":memory:")
        app = MooneyHttpApp(wal)
        st, body = app.dispatch("POST", "/api/v1/mooney/batches", b'{"batch_id": "", "records": []}')
        self.assertEqual(st, 400)
        self.assertEqual(body["error"], "invalid_request")
        wal.close()

    def test_cli_demo_bench_and_fault_replay(self) -> None:
        for args in (["demo"], ["bench", "--items", "200", "--batch-size", "25"], ["fault-replay"]):
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(args)
            self.assertEqual(rc, 0)
            parsed = json.loads(buf.getvalue())
            self.assertIsInstance(parsed, dict)

    def test_ephemeral_port_http_smoke(self) -> None:
        server, app = build_server(host="127.0.0.1", port=0, db_path=":memory:")
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2) as resp:
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(data["status"], "ok")
        finally:
            server.shutdown()
            server.server_close()
            app.wal.close()
            thread.join(timeout=1)


if __name__ == "__main__":
    unittest.main()
