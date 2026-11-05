"""Durable, conservative CNY reservations for a single competition run."""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import closing
from decimal import Decimal, InvalidOperation, ROUND_CEILING
from pathlib import Path


class BudgetError(RuntimeError):
    """The ledger cannot safely perform the requested operation."""


class BudgetExceeded(BudgetError):
    """A request would exceed an authorised spending limit."""


def _micros(amount: float, *, allow_zero: bool = True) -> int:
    try:
        value = Decimal(str(amount))
        if not value.is_finite() or value < 0 or (not allow_zero and value == 0):
            raise ValueError("Money must be finite and non-negative.")
        return int((value * 1_000_000).to_integral_value(rounding=ROUND_CEILING))
    except (InvalidOperation, TypeError) as exc:
        raise ValueError("Invalid monetary amount.") from exc


class BudgetLedger:
    """Each HTTP attempt needs its own request ID and reservation.

    Unknown outcomes never receive a refund, including after a later settlement.
    An actual charge above its reservation permanently halts new reservations.
    Reopening a ledger requires its original limits; changing configuration must
    not silently create a fresh budget alongside previously incurred charges.
    """

    def __init__(
        self,
        path: Path,
        total_limit: float = 300,
        model_limit: float = 240,
        phase_limits: dict | None = None,
        infra_reserve: float = 30,
        safety_reserve: float = 30,
    ):
        self.path = Path(path)
        self.total_limit = _micros(total_limit, allow_zero=False)
        self.model_limit = _micros(model_limit, allow_zero=False)
        self.infra_reserve = _micros(infra_reserve)
        self.safety_reserve = _micros(safety_reserve)
        self.phase_limits = {
            name: _micros(value, allow_zero=False)
            for name, value in (phase_limits if phase_limits is not None else {"primary": 150, "review": 90}).items()
        }
        reserves = self.infra_reserve + self.safety_reserve
        if self.total_limit > 300_000_000:
            raise ValueError("The authorised total budget cannot exceed CNY 300.")
        if reserves < 60_000_000 or self.model_limit + reserves > self.total_limit:
            raise ValueError("At least CNY 60 must remain outside the model budget.")
        if not self.phase_limits or any(not isinstance(name, str) or not name for name in self.phase_limits):
            raise ValueError("At least one named budget phase is required.")
        if sum(self.phase_limits.values()) > self.model_limit:
            raise ValueError("Phase limits cannot exceed the model budget in total.")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        config = json.dumps({
            "total_limit": self.total_limit, "model_limit": self.model_limit,
            "phase_limits": self.phase_limits, "infra_reserve": self.infra_reserve,
            "safety_reserve": self.safety_reserve,
        }, sort_keys=True)
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("CREATE TABLE IF NOT EXISTS settings (id INTEGER PRIMARY KEY CHECK(id=1), config TEXT NOT NULL, halted INTEGER NOT NULL DEFAULT 0, ledger_id TEXT)")
            db.execute("CREATE TABLE IF NOT EXISTS reservations (request_id TEXT PRIMARY KEY, phase TEXT NOT NULL, reserved INTEGER NOT NULL, charged INTEGER NOT NULL, actual INTEGER, status TEXT NOT NULL, usage TEXT, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, settled_at TEXT)")
            if "ledger_id" not in {column[1] for column in db.execute("PRAGMA table_info(settings)")}:
                db.execute("ALTER TABLE settings ADD COLUMN ledger_id TEXT")
            db.execute("INSERT OR IGNORE INTO settings(id,config,ledger_id) VALUES(1,?,?)", (config, str(uuid.uuid4())))
            if db.execute("SELECT config FROM settings WHERE id=1").fetchone()[0] != config:
                raise BudgetError("Existing ledger limits differ; reuse the original budget configuration.")
            db.execute("UPDATE settings SET ledger_id=? WHERE id=1 AND ledger_id IS NULL", (str(uuid.uuid4()),))

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=30)
        db.execute("PRAGMA busy_timeout=30000")
        return db

    def reserve(self, phase: str, amount: float, request_id: str) -> None:
        reserved = _micros(amount, allow_zero=False)
        if phase not in self.phase_limits:
            raise ValueError("Unknown budget phase.")
        if not isinstance(request_id, str) or not request_id.strip():
            raise ValueError("A non-empty HTTP attempt ID is required.")
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT halted FROM settings WHERE id=1").fetchone()[0]:
                raise BudgetExceeded("A prior charge exceeded its reservation; review the ledger before further calls.")
            if db.execute("SELECT 1 FROM reservations WHERE request_id=?", (request_id,)).fetchone():
                raise BudgetError("HTTP attempt ID already exists; no duplicate call is permitted.")
            total, phase_total = db.execute(
                "SELECT COALESCE(SUM(charged),0), COALESCE(SUM(CASE WHEN phase=? THEN charged ELSE 0 END),0) FROM reservations", (phase,)
            ).fetchone()
            if total + reserved > self.model_limit or total + reserved + self.infra_reserve + self.safety_reserve > self.total_limit:
                raise BudgetExceeded("Insufficient remaining model budget for the complete request reservation.")
            if phase_total + reserved > self.phase_limits[phase]:
                raise BudgetExceeded("Insufficient remaining phase budget for the complete request reservation.")
            db.execute(
                "INSERT INTO reservations(request_id,phase,reserved,charged,status) VALUES(?,?,?,?, 'reserved')",
                (request_id, phase, reserved, reserved),
            )

    def settle(self, request_id: str, actual_cost: float | None, usage: dict | None = None) -> None:
        actual = None if actual_cost is None else _micros(actual_cost)
        usage_json = None if usage is None else json.dumps(usage, ensure_ascii=False, sort_keys=True, allow_nan=False)
        overrun = False
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT reserved,charged,actual,status FROM reservations WHERE request_id=?", (request_id,)).fetchone()
            if row is None:
                raise BudgetError("Cannot settle an unreserved HTTP attempt.")
            reserved, charged, previous_actual, status = row
            if status == "settled":
                if actual == previous_actual:
                    return
                raise BudgetError("A settled HTTP attempt cannot be charged or refunded twice.")
            if actual is None:
                db.execute("UPDATE reservations SET status='unknown',settled_at=CURRENT_TIMESTAMP WHERE request_id=?", (request_id,))
                return
            new_charge = max(charged, actual) if status == "unknown" else actual
            db.execute(
                "UPDATE reservations SET actual=?,charged=?,status='settled',usage=?,settled_at=CURRENT_TIMESTAMP WHERE request_id=?",
                (actual, new_charge, usage_json, request_id),
            )
            if actual > reserved:
                db.execute("UPDATE settings SET halted=1 WHERE id=1")
                overrun = True
        if overrun:
            raise BudgetExceeded("Actual usage exceeded the reserved upper bound; recorded charge and halted new requests.")

    def summary(self) -> dict:
        with closing(self._connect()) as db, db:
            db.execute("BEGIN")
            rows = db.execute("SELECT phase,COALESCE(SUM(charged),0) FROM reservations GROUP BY phase").fetchall()
            counts = dict(db.execute("SELECT status,COUNT(*) FROM reservations GROUP BY status").fetchall())
            halted, ledger_id = db.execute("SELECT halted,ledger_id FROM settings WHERE id=1").fetchone()
            known_actual = db.execute("SELECT COALESCE(SUM(actual),0) FROM reservations").fetchone()[0]
            finalized = db.execute("SELECT COALESCE(SUM(charged),0) FROM reservations WHERE status!='reserved'").fetchone()[0]
        phase_totals = {name: 0 for name in self.phase_limits}
        phase_totals.update(dict(rows))
        committed = sum(phase_totals.values())
        return {
            "ledger_id": ledger_id,
            "total_limit": self.total_limit / 1_000_000,
            "model_limit": self.model_limit / 1_000_000,
            "phase_limits": {name: value / 1_000_000 for name, value in self.phase_limits.items()},
            "infra_reserve": self.infra_reserve / 1_000_000,
            "safety_reserve": self.safety_reserve / 1_000_000,
            "model_committed_cny": committed / 1_000_000,
            "model_finalized_cny": finalized / 1_000_000,
            "known_actual_cny": known_actual / 1_000_000,
            "phase_committed_cny": {name: value / 1_000_000 for name, value in phase_totals.items()},
            "available_model_cny": max(0, self.model_limit - committed) / 1_000_000,
            "phase_available_cny": {name: max(0, limit - phase_totals[name]) / 1_000_000 for name, limit in self.phase_limits.items()},
            "in_flight_count": counts.get("reserved", 0),
            "unknown_count": counts.get("unknown", 0),
            "request_count": sum(counts.values()),
            "halted": bool(halted),
        }

    def verify_checkpoint(self, snapshot: dict, request_ids) -> None:
        """Reject a substituted/rolled-back ledger before resuming model calls.

        In-flight reservations can legitimately settle below their upper bound.
        Finalized charges (including unknown outcomes) and the request count
        cannot decrease, so they provide the durable rollback checks.
        """
        required = {"ledger_id", "model_committed_cny", "model_finalized_cny", "request_count"}
        if not isinstance(snapshot, dict) or not required <= snapshot.keys():
            raise BudgetError("Checkpoint lacks its budget identity or totals; restore a matching audited checkpoint and ledger.")
        if not isinstance(snapshot["ledger_id"], str) or not snapshot["ledger_id"]:
            raise BudgetError("Checkpoint has an invalid budget identity.")
        count = snapshot["request_count"]
        if type(count) is not int or count < 0:
            raise BudgetError("Checkpoint has an invalid budget request count.")
        floor = _micros(snapshot["model_finalized_cny"])
        if floor > _micros(snapshot["model_committed_cny"]):
            raise BudgetError("Checkpoint budget totals are inconsistent.")
        with closing(self._connect()) as db, db:
            db.execute("BEGIN")
            if db.execute("SELECT ledger_id FROM settings WHERE id=1").fetchone()[0] != snapshot["ledger_id"]:
                raise BudgetError("Budget ledger identity does not match the restored checkpoint.")
            current_count, finalized = db.execute(
                "SELECT COUNT(*),COALESCE(SUM(CASE WHEN status!='reserved' THEN charged ELSE 0 END),0) FROM reservations"
            ).fetchone()
            if current_count < count or finalized < floor:
                raise BudgetError("Budget ledger is older than the checkpoint; restoring it would reset incurred costs.")
            for request_id in set(request_ids):
                row = db.execute("SELECT status FROM reservations WHERE request_id=?", (request_id,)).fetchone()
                if row is None or row[0] != "settled":
                    raise BudgetError("A completed model request is missing or unsettled in the restored budget ledger.")
