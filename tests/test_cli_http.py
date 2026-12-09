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

    def test_shadow_trial_full_http_workflow_and_ledger_isolation(self) -> None:
        wal = MixSnapshotWal(":memory:")
        app = MooneyHttpApp(wal)

        st_routes, routes = app.dispatch("GET", "/routes")
        self.assertEqual(st_routes, 200)
        paths = {r["path"] for r in routes["routes"]}
        self.assertIn("/api/v1/mooney/shadow/trials", paths)

        create_body = json.dumps({
            "trial_id": "http-shadow-1",
            "candidate_policy": {
                "version_id": 2,
                "rubber_grade": "NR-SMR20",
                "torque_center": 120.0,
                "torque_scale": 0.01,
                "temp_ref_c": 110.0,
                "temp_scale": 25.0,
                "viscosity_bias": 61.5,
                "lr_decay": 0.95,
                "max_grad_norm": 1.0,
                "scorch_max_delta": 4.0,
            },
        }).encode("utf-8")
        st_created, created = app.dispatch("POST", "/api/v1/mooney/shadow/trials", create_body)
        self.assertEqual(st_created, 201)
        self.assertEqual(created["candidate_version"], 2)

        # Duplicate trial id conflicts.
        st_dup, _ = app.dispatch("POST", "/api/v1/mooney/shadow/trials", create_body)
        self.assertEqual(st_dup, 409)

        st_list, listed = app.dispatch("GET", "/api/v1/mooney/shadow/trials")
        self.assertEqual(st_list, 200)
        self.assertEqual(listed["trial_ids"], ["http-shadow-1"])

        records = generate_banbury_corpus(30, policy_version=1, batch_id="shadow-http-b1")
        batch_body = json.dumps({"batch_id": "shadow-http-b1", "records": records}).encode("utf-8")
        for idx in range(3):
            batch = generate_banbury_corpus(30, policy_version=1, batch_id=f"sh-b{idx}")
            st_b, report = app.dispatch(
                "POST",
                "/api/v1/mooney/shadow/trials/http-shadow-1/batches",
                json.dumps({"batch_id": f"sh-b{idx}", "records": batch}).encode(),
            )
            self.assertEqual(st_b, 200)
            self.assertIn("incumbent_verdict", report["batches"][0])

        st_bench, bench = app.dispatch(
            "POST",
            "/api/v1/mooney/shadow/trials/http-shadow-1/benchmark",
            json.dumps({"items": 500}).encode(),
        )
        self.assertEqual(st_bench, 200)
        self.assertTrue(bench["within_budget"])

        st_gate, gate = app.dispatch(
            "POST", "/api/v1/mooney/shadow/trials/http-shadow-1/gate", b""
        )
        self.assertEqual(st_gate, 200)
        self.assertEqual(gate["decision"], "PUBLISH")

        # Shadow activity must not appear in the formal ledger.
        st_audit, audit = app.dispatch("GET", "/api/v1/mooney/audit?limit=50")
        self.assertEqual(st_audit, 200)
        self.assertEqual(audit["audit_count"], 0)
        self.assertEqual(wal.count_checkpoints(), 0)

        st_pub, published = app.dispatch(
            "POST",
            "/api/v1/mooney/shadow/trials/http-shadow-1/publish",
            json.dumps({}).encode(),
        )
        self.assertEqual(st_pub, 200)
        self.assertEqual(published["published_version"], 2)
        self.assertEqual(wal.get_active_policy().version_id, 2)

        # Publishing twice is a lifecycle conflict.
        st_again, _ = app.dispatch(
            "POST",
            "/api/v1/mooney/shadow/trials/http-shadow-1/publish",
            b"{}",
        )
        self.assertEqual(st_again, 409)
        wal.close()

    def test_shadow_missing_trial_and_bad_payload(self) -> None:
        wal = MixSnapshotWal(":memory:")
        app = MooneyHttpApp(wal)
        st_missing, _ = app.dispatch(
            "GET", "/api/v1/mooney/shadow/trials/does-not-exist"
        )
        self.assertEqual(st_missing, 404)
        st_bad, body = app.dispatch(
            "POST", "/api/v1/mooney/shadow/trials", b'{"trial_id": "x"}'
        )
        self.assertEqual(st_bad, 400)
        self.assertEqual(body["error"], "invalid_request")
        wal.close()

    def test_cli_demo_bench_and_fault_replay(self) -> None:
        for args in (
            ["demo"],
            ["bench", "--items", "200", "--batch-size", "25"],
            ["fault-replay"],
            ["shadow"],
        ):
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(args)
            self.assertEqual(rc, 0)
            parsed = json.loads(buf.getvalue())
            self.assertIsInstance(parsed, dict)

        # Shadow demo asserts its own core guarantees.
        buf = io.StringIO()
        with redirect_stdout(buf):
            cli_main(["shadow"])
        shadow = json.loads(buf.getvalue())
        self.assertTrue(shadow["order_invariant"])
        self.assertTrue(shadow["formal_ledger_untouched"])
        self.assertIn(shadow["gate"]["decision"], {"PUBLISH", "CONTINUE_TRIAL", "RETRACT"})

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
