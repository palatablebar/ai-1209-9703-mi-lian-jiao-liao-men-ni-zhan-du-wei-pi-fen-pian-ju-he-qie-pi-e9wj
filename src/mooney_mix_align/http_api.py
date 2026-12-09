"""Standard-library ThreadingHTTPServer API for mooney_mix_align."""

import json
import os
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from .banbury_chunk_in.contracts import InvalidTelemetryError
from .mix_parity_runner.service import process_mix_batch
from .mix_snapshot_wal.contracts import OptimisticLockError, PolicyNotFoundError
from .mix_snapshot_wal.service import MixSnapshotWal
from .mooney_audit_diff.service import fetch_audit_feed
from .viscosity_lr_step.service import initial_drift_state

REGISTERED_ROUTES = (
    {"method": "GET", "path": "/healthz"},
    {"method": "GET", "path": "/routes"},
    {"method": "GET", "path": "/api/v1/mooney/state"},
    {"method": "POST", "path": "/api/v1/mooney/batches"},
    {"method": "POST", "path": "/api/v1/mooney/policies/rollback"},
    {"method": "GET", "path": "/api/v1/mooney/audit"},
)


class MooneyHttpApp:
    """Route dispatcher and stateful service facade over MixSnapshotWal."""

    def __init__(self, wal: MixSnapshotWal) -> None:
        self.wal = wal

    def get_state(self) -> dict[str, Any]:
        policy = self.wal.get_active_policy()
        ckpt = self.wal.get_latest_checkpoint(policy.version_id)
        model = initial_drift_state(policy.version_id, ckpt)
        return {
            "policy": asdict(policy),
            "model": asdict(model),
            "checkpoint_count": self.wal.count_checkpoints(),
            "quarantined_count": len(self.wal.list_quarantined()),
        }

    def dispatch(
        self,
        method: str,
        raw_path: str,
        body_bytes: bytes = b"",
    ) -> tuple[int, dict[str, Any]]:
        parsed = urlparse(raw_path)
        path = parsed.path
        query = parse_qs(parsed.query)
        upper = method.upper()

        if upper == "GET" and path == "/healthz":
            policy = self.wal.get_active_policy()
            return HTTPStatus.OK, {
                "status": "ok",
                "active_policy_version": policy.version_id,
                "rev": policy.rev,
                "checkpoints": self.wal.count_checkpoints(),
            }

        if upper == "GET" and path == "/routes":
            return HTTPStatus.OK, {"routes": list(REGISTERED_ROUTES)}

        if upper == "GET" and path == "/api/v1/mooney/state":
            return HTTPStatus.OK, self.get_state()

        if upper == "GET" and path == "/api/v1/mooney/audit":
            limit = int(query.get("limit", ["50"])[0])
            return HTTPStatus.OK, fetch_audit_feed(self.wal, limit=max(1, min(500, limit)))

        if upper == "POST" and path == "/api/v1/mooney/batches":
            return self._handle_post_batch(body_bytes)

        if upper == "POST" and path == "/api/v1/mooney/policies/rollback":
            return self._handle_post_rollback(body_bytes)

        return HTTPStatus.NOT_FOUND, {"error": "route_not_found", "path": path, "method": upper}

    @staticmethod
    def _parse_json_body(body_bytes: bytes) -> dict[str, Any]:
        if not body_bytes:
            raise ValueError("Empty JSON request body")
        payload = json.loads(body_bytes.decode("utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("JSON body must be an object")
        return payload

    def _handle_post_batch(self, body_bytes: bytes) -> tuple[int, dict[str, Any]]:
        try:
            body = self._parse_json_body(body_bytes)
            batch_id = body.get("batch_id")
            records = body.get("records")
            if not isinstance(batch_id, str) or not batch_id.strip():
                raise InvalidTelemetryError("batch_id must be a non-empty string")
            if not isinstance(records, list) or not records:
                raise InvalidTelemetryError("records must be a non-empty list")
            snap = process_mix_batch(
                wal=self.wal,
                batch_id=batch_id.strip(),
                records=records,
                idempotency_key=body.get("idempotency_key"),
                chunk_size=int(body.get("chunk_size", 32)),
                cutoff_ts=body.get("cutoff_ts"),
                expected_rev=body.get("expected_rev"),
                by_shard=bool(body.get("by_shard", False)),
            )
            return HTTPStatus.OK, {
                "summary": asdict(snap.summary),
                "quarantined_batches": list(snap.quarantined_batches),
                "recent_entries": snap.recent_entries,
            }
        except OptimisticLockError as exc:
            return HTTPStatus.CONFLICT, {"error": "optimistic_lock_conflict", "detail": str(exc)}
        except (InvalidTelemetryError, ValueError, json.JSONDecodeError, TypeError) as exc:
            return HTTPStatus.BAD_REQUEST, {"error": "invalid_request", "detail": str(exc)}

    def _handle_post_rollback(self, body_bytes: bytes) -> tuple[int, dict[str, Any]]:
        try:
            body = self._parse_json_body(body_bytes)
            if "target_version" not in body:
                raise ValueError("target_version is required")
            target_version = int(body["target_version"])
            expected_rev = body.get("expected_rev")
            reason = str(body.get("reason", "POLICY_ROLLBACK"))
            res = self.wal.rollback_policy(
                target_version=target_version,
                expected_rev=int(expected_rev) if expected_rev is not None else None,
                reason=reason,
            )
            return HTTPStatus.OK, res
        except PolicyNotFoundError as exc:
            return HTTPStatus.NOT_FOUND, {"error": "policy_not_found", "detail": str(exc)}
        except OptimisticLockError as exc:
            return HTTPStatus.CONFLICT, {"error": "optimistic_lock_conflict", "detail": str(exc)}
        except (ValueError, json.JSONDecodeError, TypeError) as exc:
            return HTTPStatus.BAD_REQUEST, {"error": "invalid_request", "detail": str(exc)}


def make_handler(app: MooneyHttpApp) -> type[BaseHTTPRequestHandler]:
    class MooneyHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send(self, status: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            status, payload = app.dispatch("GET", self.path)
            self._send(status, payload)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length) if length > 0 else b""
            status, payload = app.dispatch("POST", self.path, body)
            self._send(status, payload)

    return MooneyHandler


def build_server(
    host: str = "0.0.0.0",
    port: int = 8000,
    db_path: str | None = None,
) -> tuple[ThreadingHTTPServer, MooneyHttpApp]:
    resolved_db = db_path or os.environ.get("MOONEY_DB_PATH", ":memory:")
    wal = MixSnapshotWal(resolved_db)
    app = MooneyHttpApp(wal)
    server = ThreadingHTTPServer((host, port), make_handler(app))
    return server, app
