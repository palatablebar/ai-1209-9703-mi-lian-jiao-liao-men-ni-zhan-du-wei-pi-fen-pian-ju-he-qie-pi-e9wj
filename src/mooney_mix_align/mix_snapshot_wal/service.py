"""SQLite WAL persistence for recipe policy versions and checkpoints."""

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .contracts import (
    AuditLedgerRow,
    MixCheckpoint,
    OptimisticLockError,
    PolicyNotFoundError,
    QuarantineRecord,
    RecipePolicy,
)

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[3] / "config" / "defaults.json"

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS recipe_policies (
    version_id INTEGER PRIMARY KEY,
    rubber_grade TEXT NOT NULL,
    torque_center REAL NOT NULL,
    torque_scale REAL NOT NULL,
    temp_ref_c REAL NOT NULL,
    temp_scale REAL NOT NULL,
    viscosity_bias REAL NOT NULL,
    lr_decay REAL NOT NULL,
    max_grad_norm REAL NOT NULL,
    scorch_max_delta REAL NOT NULL,
    rev INTEGER NOT NULL,
    active INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS mix_checkpoints (
    ckpt_id INTEGER PRIMARY KEY AUTOINCREMENT,
    policy_version INTEGER NOT NULL,
    rev INTEGER NOT NULL,
    step_index INTEGER NOT NULL,
    sample_count INTEGER NOT NULL,
    torque_coeff REAL NOT NULL,
    temp_coeff REAL NOT NULL,
    intercept_bias REAL NOT NULL,
    anchor_t_q TEXT NOT NULL,
    anchor_c_q TEXT NOT NULL,
    anchor_y_q TEXT NOT NULL,
    sum_t_q TEXT NOT NULL,
    sum_c_q TEXT NOT NULL,
    sum_y_q TEXT NOT NULL,
    sum_tt_q TEXT NOT NULL,
    sum_tc_q TEXT NOT NULL,
    sum_cc_q TEXT NOT NULL,
    sum_ty_q TEXT NOT NULL,
    sum_cy_q TEXT NOT NULL,
    status TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS idempotency_commits (
    idempotency_key TEXT PRIMARY KEY,
    batch_id TEXT NOT NULL,
    policy_version INTEGER NOT NULL,
    result_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS quarantine_batches (
    batch_id TEXT PRIMARY KEY,
    policy_version INTEGER NOT NULL,
    reason TEXT NOT NULL,
    scorch_delta REAL NOT NULL,
    retracted INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS audit_ledger (
    entry_id INTEGER PRIMARY KEY AUTOINCREMENT,
    batch_id TEXT NOT NULL,
    policy_version INTEGER NOT NULL,
    action TEXT NOT NULL,
    pre_mse REAL NOT NULL,
    post_mse REAL NOT NULL,
    drift_norm REAL NOT NULL,
    active_slots INTEGER NOT NULL,
    masked_slots INTEGER NOT NULL,
    quarantined INTEGER NOT NULL,
    created_at TEXT NOT NULL
);
"""


def load_default_policy() -> RecipePolicy:
    if DEFAULT_CONFIG_PATH.is_file():
        raw = json.loads(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
        pol = raw["default_policy"]
        return RecipePolicy(
            version_id=int(pol["version_id"]),
            rubber_grade=str(pol["rubber_grade"]),
            torque_center=float(pol["torque_center"]),
            torque_scale=float(pol["torque_scale"]),
            temp_ref_c=float(pol["temp_ref_c"]),
            temp_scale=float(pol["temp_scale"]),
            viscosity_bias=float(pol["viscosity_bias"]),
            lr_decay=float(pol["lr_decay"]),
            max_grad_norm=float(pol["max_grad_norm"]),
            scorch_max_delta=float(pol["scorch_max_delta"]),
            rev=1,
            active=True,
        )
    return RecipePolicy(1, "NR-SMR20", 120.0, 0.01, 110.0, 25.0, 62.0, 0.92, 0.5, 4.5, 1, True)


class MixSnapshotWal:
    """Thread-safe SQLite WAL store for compounding policies and mix checkpoints."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self.db_path = db_path
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(db_path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        if db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.executescript(SCHEMA_SQL)
        self._seed_default_policy()

    def close(self) -> None:
        self._conn.close()

    def _seed_default_policy(self) -> None:
        row = self._conn.execute("SELECT COUNT(*) AS cnt FROM recipe_policies").fetchone()
        if row["cnt"] == 0:
            p = load_default_policy()
            self._conn.execute(
                """INSERT INTO recipe_policies
                (version_id, rubber_grade, torque_center, torque_scale, temp_ref_c, temp_scale,
                 viscosity_bias, lr_decay, max_grad_norm, scorch_max_delta, rev, active)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (p.version_id, p.rubber_grade, p.torque_center, p.torque_scale, p.temp_ref_c,
                 p.temp_scale, p.viscosity_bias, p.lr_decay, p.max_grad_norm, p.scorch_max_delta,
                 p.rev, 1),
            )

    @staticmethod
    def _row_to_policy(row: sqlite3.Row) -> RecipePolicy:
        return RecipePolicy(
            version_id=int(row["version_id"]),
            rubber_grade=str(row["rubber_grade"]),
            torque_center=float(row["torque_center"]),
            torque_scale=float(row["torque_scale"]),
            temp_ref_c=float(row["temp_ref_c"]),
            temp_scale=float(row["temp_scale"]),
            viscosity_bias=float(row["viscosity_bias"]),
            lr_decay=float(row["lr_decay"]),
            max_grad_norm=float(row["max_grad_norm"]),
            scorch_max_delta=float(row["scorch_max_delta"]),
            rev=int(row["rev"]),
            active=bool(row["active"]),
        )

    @staticmethod
    def _row_to_ckpt(row: sqlite3.Row) -> MixCheckpoint:
        return MixCheckpoint(
            ckpt_id=int(row["ckpt_id"]),
            policy_version=int(row["policy_version"]),
            rev=int(row["rev"]),
            step_index=int(row["step_index"]),
            sample_count=int(row["sample_count"]),
            torque_coeff=float(row["torque_coeff"]),
            temp_coeff=float(row["temp_coeff"]),
            intercept_bias=float(row["intercept_bias"]),
            anchor_t_q=int(row["anchor_t_q"]),
            anchor_c_q=int(row["anchor_c_q"]),
            anchor_y_q=int(row["anchor_y_q"]),
            sum_t_q=int(row["sum_t_q"]),
            sum_c_q=int(row["sum_c_q"]),
            sum_y_q=int(row["sum_y_q"]),
            sum_tt_q=int(row["sum_tt_q"]),
            sum_tc_q=int(row["sum_tc_q"]),
            sum_cc_q=int(row["sum_cc_q"]),
            sum_ty_q=int(row["sum_ty_q"]),
            sum_cy_q=int(row["sum_cy_q"]),
            status=str(row["status"]),
        )

    def get_active_policy(self) -> RecipePolicy:
        row = self._conn.execute(
            "SELECT * FROM recipe_policies WHERE active=1 ORDER BY version_id DESC LIMIT 1"
        ).fetchone()
        if row is None:
            raise PolicyNotFoundError("No active recipe policy found")
        return self._row_to_policy(row)

    def get_policy(self, version_id: int) -> RecipePolicy:
        row = self._conn.execute(
            "SELECT * FROM recipe_policies WHERE version_id=?", (version_id,)
        ).fetchone()
        if row is None:
            raise PolicyNotFoundError(f"Policy version {version_id} not found")
        return self._row_to_policy(row)

    def publish_policy(self, policy: RecipePolicy, expected_rev: int | None = None) -> RecipePolicy:
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            active_row = self._conn.execute(
                "SELECT version_id, rev FROM recipe_policies WHERE active=1 LIMIT 1"
            ).fetchone()
            cur_rev = int(active_row["rev"]) if active_row is not None else 0
            if expected_rev is not None and cur_rev != expected_rev:
                raise OptimisticLockError(
                    f"Expected rev {expected_rev}, actual {cur_rev}"
                )
            next_rev = cur_rev + 1
            self._conn.execute("UPDATE recipe_policies SET active=0")
            self._conn.execute(
                """INSERT INTO recipe_policies
                (version_id, rubber_grade, torque_center, torque_scale, temp_ref_c, temp_scale,
                 viscosity_bias, lr_decay, max_grad_norm, scorch_max_delta, rev, active)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)
                ON CONFLICT(version_id) DO UPDATE SET
                 rubber_grade=excluded.rubber_grade,
                 torque_center=excluded.torque_center,
                 torque_scale=excluded.torque_scale,
                 temp_ref_c=excluded.temp_ref_c,
                 temp_scale=excluded.temp_scale,
                 viscosity_bias=excluded.viscosity_bias,
                 lr_decay=excluded.lr_decay,
                 max_grad_norm=excluded.max_grad_norm,
                 scorch_max_delta=excluded.scorch_max_delta,
                 rev=excluded.rev,
                 active=1""",
                (policy.version_id, policy.rubber_grade, policy.torque_center, policy.torque_scale,
                 policy.temp_ref_c, policy.temp_scale, policy.viscosity_bias, policy.lr_decay,
                 policy.max_grad_norm, policy.scorch_max_delta, next_rev),
            )
            self._conn.execute("COMMIT")
        except Exception:
            self._conn.execute("ROLLBACK")
            raise
        return self.get_policy(policy.version_id)

    def get_latest_checkpoint(self, policy_version: int | None = None) -> MixCheckpoint | None:
        if policy_version is None:
            row = self._conn.execute(
                "SELECT * FROM mix_checkpoints WHERE status='COMMITTED' ORDER BY ckpt_id DESC LIMIT 1"
            ).fetchone()
        else:
            row = self._conn.execute(
                "SELECT * FROM mix_checkpoints WHERE status='COMMITTED' AND policy_version=? ORDER BY ckpt_id DESC LIMIT 1",
                (policy_version,),
            ).fetchone()
        return self._row_to_ckpt(row) if row is not None else None

    def count_checkpoints(self) -> int:
        row = self._conn.execute(
            "SELECT COUNT(*) AS cnt FROM mix_checkpoints WHERE status='COMMITTED'"
        ).fetchone()
        return int(row["cnt"])

    def commit_batch_atomic(
        self,
        idempotency_key: str,
        batch_id: str,
        checkpoint: MixCheckpoint | None,
        audit_row: AuditLedgerRow,
        expected_rev: int | None = None,
        quarantine: QuarantineRecord | None = None,
        summary_payload: dict[str, Any] | None = None,
    ) -> tuple[bool, dict[str, Any]]:
        now_iso = audit_row.created_at or datetime.now(timezone.utc).isoformat()
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            existing = self._conn.execute(
                "SELECT result_json FROM idempotency_commits WHERE idempotency_key=?",
                (idempotency_key,),
            ).fetchone()
            if existing is not None:
                self._conn.execute("COMMIT")
                return True, json.loads(existing["result_json"])

            active_row = self._conn.execute(
                "SELECT version_id, rev FROM recipe_policies WHERE active=1 LIMIT 1"
            ).fetchone()
            if active_row is None:
                raise PolicyNotFoundError("No active policy")
            cur_rev = int(active_row["rev"])
            if expected_rev is not None and cur_rev != expected_rev:
                raise OptimisticLockError(
                    f"Optimistic lock mismatch: expected rev={expected_rev}, actual rev={cur_rev}"
                )
            next_rev = cur_rev + 1
            upd = self._conn.execute(
                "UPDATE recipe_policies SET rev=? WHERE version_id=? AND rev=?",
                (next_rev, int(active_row["version_id"]), cur_rev),
            )
            if upd.rowcount == 0:
                raise OptimisticLockError("Concurrent policy revision update detected")

            ckpt_id = 0
            if checkpoint is not None:
                cur = self._conn.execute(
                    """INSERT INTO mix_checkpoints
                    (policy_version, rev, step_index, sample_count, torque_coeff, temp_coeff,
                     intercept_bias, anchor_t_q, anchor_c_q, anchor_y_q, sum_t_q, sum_c_q,
                     sum_y_q, sum_tt_q, sum_tc_q, sum_cc_q, sum_ty_q, sum_cy_q, status)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        checkpoint.policy_version, next_rev, checkpoint.step_index,
                        checkpoint.sample_count, checkpoint.torque_coeff, checkpoint.temp_coeff,
                        checkpoint.intercept_bias, str(checkpoint.anchor_t_q),
                        str(checkpoint.anchor_c_q), str(checkpoint.anchor_y_q),
                        str(checkpoint.sum_t_q), str(checkpoint.sum_c_q), str(checkpoint.sum_y_q),
                        str(checkpoint.sum_tt_q), str(checkpoint.sum_tc_q), str(checkpoint.sum_cc_q),
                        str(checkpoint.sum_ty_q), str(checkpoint.sum_cy_q), "COMMITTED",
                    ),
                )
                ckpt_id = int(cur.lastrowid)

            if quarantine is not None:
                self._conn.execute(
                    """INSERT INTO quarantine_batches (batch_id, policy_version, reason, scorch_delta, retracted)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(batch_id) DO UPDATE SET
                     policy_version=excluded.policy_version,
                     reason=excluded.reason,
                     scorch_delta=excluded.scorch_delta,
                     retracted=excluded.retracted""",
                    (quarantine.batch_id, quarantine.policy_version, quarantine.reason,
                     quarantine.scorch_delta, int(quarantine.retracted)),
                )

            self._conn.execute(
                """INSERT INTO audit_ledger
                (batch_id, policy_version, action, pre_mse, post_mse, drift_norm,
                 active_slots, masked_slots, quarantined, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (batch_id, audit_row.policy_version, audit_row.action, audit_row.pre_mse,
                 audit_row.post_mse, audit_row.drift_norm, audit_row.active_slots,
                 audit_row.masked_slots, int(audit_row.quarantined), now_iso),
            )

            payload = dict(summary_payload or {})
            payload["rev"] = next_rev
            payload["ckpt_id"] = ckpt_id
            payload["idempotent_replay"] = False
            self._conn.execute(
                """INSERT INTO idempotency_commits (idempotency_key, batch_id, policy_version, result_json)
                VALUES (?, ?, ?, ?)""",
                (idempotency_key, batch_id, audit_row.policy_version, json.dumps(payload)),
            )
            self._conn.execute("COMMIT")
            return False, payload
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    def rollback_policy(
        self,
        target_version: int,
        expected_rev: int | None = None,
        reason: str = "POLICY_ROLLBACK",
    ) -> dict[str, Any]:
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            target = self._conn.execute(
                "SELECT * FROM recipe_policies WHERE version_id=?", (target_version,)
            ).fetchone()
            if target is None:
                raise PolicyNotFoundError(f"Target policy version {target_version} not found")
            active_row = self._conn.execute(
                "SELECT version_id, rev FROM recipe_policies WHERE active=1 LIMIT 1"
            ).fetchone()
            cur_rev = int(active_row["rev"]) if active_row is not None else 0
            if expected_rev is not None and cur_rev != expected_rev:
                raise OptimisticLockError(
                    f"Optimistic lock mismatch on rollback: expected {expected_rev}, actual {cur_rev}"
                )
            next_rev = cur_rev + 1
            stale_rows = self._conn.execute(
                "SELECT DISTINCT batch_id, policy_version FROM audit_ledger WHERE policy_version > ? AND quarantined=0",
                (target_version,),
            ).fetchall()
            self._conn.execute(
                "UPDATE mix_checkpoints SET status='ROLLED_BACK' WHERE policy_version > ? AND status='COMMITTED'",
                (target_version,),
            )
            for srow in stale_rows:
                self._conn.execute(
                    """INSERT INTO quarantine_batches (batch_id, policy_version, reason, scorch_delta, retracted)
                    VALUES (?, ?, ?, 0.0, 1)
                    ON CONFLICT(batch_id) DO UPDATE SET reason=excluded.reason, retracted=1""",
                    (srow["batch_id"], int(srow["policy_version"]), reason),
                )
            self._conn.execute("UPDATE recipe_policies SET active=0")
            self._conn.execute(
                "UPDATE recipe_policies SET active=1, rev=? WHERE version_id=?",
                (next_rev, target_version),
            )
            now_iso = datetime.now(timezone.utc).isoformat()
            self._conn.execute(
                """INSERT INTO audit_ledger
                (batch_id, policy_version, action, pre_mse, post_mse, drift_norm,
                 active_slots, masked_slots, quarantined, created_at)
                VALUES (?, ?, 'ROLLBACK', 0.0, 0.0, 0.0, 0, ?, 1, ?)""",
                (f"rollback-to-v{target_version}", target_version, len(stale_rows), now_iso),
            )
            self._conn.execute("COMMIT")
        except Exception:
            self._conn.execute("ROLLBACK")
            raise
        restored = self.get_latest_checkpoint(target_version)
        return {
            "active_policy_version": target_version,
            "rev": next_rev,
            "isolated_batches": [str(r["batch_id"]) for r in stale_rows],
            "restored_ckpt_id": restored.ckpt_id if restored else 0,
        }

    def retract_batch(self, batch_id: str, reason: str = "BATCH_RETRACTED") -> dict[str, Any]:
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            pol = self.get_active_policy()
            self._conn.execute(
                """INSERT INTO quarantine_batches (batch_id, policy_version, reason, scorch_delta, retracted)
                VALUES (?, ?, ?, 0.0, 1)
                ON CONFLICT(batch_id) DO UPDATE SET reason=excluded.reason, retracted=1""",
                (batch_id, pol.version_id, reason),
            )
            self._conn.execute(
                """INSERT INTO audit_ledger
                (batch_id, policy_version, action, pre_mse, post_mse, drift_norm,
                 active_slots, masked_slots, quarantined, created_at)
                VALUES (?, ?, 'RETRACT', 0.0, 0.0, 0.0, 0, 0, 1, ?)""",
                (batch_id, pol.version_id, datetime.now(timezone.utc).isoformat()),
            )
            self._conn.execute("COMMIT")
        except Exception:
            self._conn.execute("ROLLBACK")
            raise
        return {"batch_id": batch_id, "retracted": True, "reason": reason}

    def is_batch_quarantined(self, batch_id: str) -> bool:
        row = self._conn.execute(
            "SELECT 1 FROM quarantine_batches WHERE batch_id=?", (batch_id,)
        ).fetchone()
        return row is not None

    def list_quarantined(self) -> list[QuarantineRecord]:
        rows = self._conn.execute("SELECT * FROM quarantine_batches ORDER BY batch_id").fetchall()
        return [
            QuarantineRecord(
                batch_id=str(r["batch_id"]),
                policy_version=int(r["policy_version"]),
                reason=str(r["reason"]),
                scorch_delta=float(r["scorch_delta"]),
                retracted=bool(r["retracted"]),
            )
            for r in rows
        ]

    def list_audit(self, limit: int = 50) -> list[AuditLedgerRow]:
        rows = self._conn.execute(
            "SELECT * FROM audit_ledger ORDER BY entry_id DESC LIMIT ?", (limit,)
        ).fetchall()
        return [
            AuditLedgerRow(
                entry_id=int(r["entry_id"]),
                batch_id=str(r["batch_id"]),
                policy_version=int(r["policy_version"]),
                action=str(r["action"]),
                pre_mse=float(r["pre_mse"]),
                post_mse=float(r["post_mse"]),
                drift_norm=float(r["drift_norm"]),
                active_slots=int(r["active_slots"]),
                masked_slots=int(r["masked_slots"]),
                quarantined=bool(r["quarantined"]),
                created_at=str(r["created_at"]),
            )
            for r in rows
        ]
