from __future__ import annotations

import csv
import functools
import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from backend.config import DEFAULT_DB_PATH


def _locked(method):
    """One thread at a time on the shared connection. The serial thread (fill levels),
    the vision thread (sorts) and the test-mode label thread all write through it, and
    sqlite3 transactions from two threads at once fail or lose rows."""

    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)

    return wrapper


class Storage:
    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._init_tables()

    @_locked
    def _init_tables(self) -> None:
        with self.conn:
            self.conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS sorts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    item_id INTEGER,
                    vision_label TEXT,
                    confidence REAL,
                    probs_json TEXT,
                    retakes INTEGER,
                    latency_ms REAL,
                    model_version TEXT,
                    metal_detected INTEGER NOT NULL,
                    final_bin TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    mismatch INTEGER NOT NULL,
                    true_label TEXT,
                    response_ms REAL
                );

                CREATE TABLE IF NOT EXISTS fill_levels (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    metal_pct INTEGER NOT NULL,
                    plastic_pct INTEGER NOT NULL,
                    paper_pct INTEGER NOT NULL
                );
                """
            )
            # Databases made before response_ms existed get the column added.
            cols = {r["name"] for r in self.conn.execute("PRAGMA table_info(sorts)")}
            if "response_ms" not in cols:
                self.conn.execute("ALTER TABLE sorts ADD COLUMN response_ms REAL")

    @_locked
    def log_sort(
        self,
        *,
        item_id: int | None,
        vision_label: str | None,
        confidence: float | None,
        probs: dict[str, float] | None,
        retakes: int | None,
        latency_ms: float | None,
        model_version: str | None,
        metal_detected: bool,
        final_bin: str,
        reason: str,
        mismatch: bool,
        timestamp: str | None = None,
        true_label: str | None = None,
        response_ms: float | None = None,
    ) -> int:
        ts = timestamp or datetime.now(timezone.utc).isoformat(timespec="milliseconds")
        with self.conn:
            cur = self.conn.execute(
                """
                INSERT INTO sorts (
                    timestamp, item_id, vision_label, confidence, probs_json,
                    retakes, latency_ms, model_version, metal_detected,
                    final_bin, reason, mismatch, true_label, response_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ts,
                    item_id,
                    vision_label,
                    confidence,
                    json.dumps(probs) if probs is not None else None,
                    retakes,
                    latency_ms,
                    model_version,
                    int(metal_detected),
                    final_bin,
                    reason,
                    int(mismatch),
                    true_label,
                    response_ms,
                ),
            )
            return int(cur.lastrowid)

    @_locked
    def update_true_label(self, sort_id: int, true_label: str) -> None:
        with self.conn:
            self.conn.execute(
                "UPDATE sorts SET true_label = ? WHERE id = ?",
                (true_label, sort_id),
            )

    @_locked
    def mark_late_metal(self, sort_id: int) -> None:
        """The metal sensor fired after the backend stopped waiting: the metal
        gate opened on its own, so this item went to the metal bin."""
        with self.conn:
            self.conn.execute(
                """
                UPDATE sorts
                SET metal_detected = 1, final_bin = 'metal',
                    reason = 'sensor_metal_late', mismatch = 0
                WHERE id = ?
                """,
                (sort_id,),
            )

    @_locked
    def attach_vision(
        self,
        sort_id: int,
        *,
        item_id: int | None,
        vision_label: str | None,
        confidence: float | None,
        probs: dict[str, float] | None,
        retakes: int | None,
        latency_ms: float | None,
        model_version: str | None,
        reason: str,
        mismatch: bool,
        response_ms: float | None,
    ) -> None:
        """Add the camera result to a sort the metal sensor logged a moment earlier,
        so one item stays one row."""
        with self.conn:
            self.conn.execute(
                """
                UPDATE sorts
                SET item_id = ?, vision_label = ?, confidence = ?, probs_json = ?,
                    retakes = ?, latency_ms = ?, model_version = ?, reason = ?,
                    mismatch = ?, response_ms = ?
                WHERE id = ?
                """,
                (
                    item_id,
                    vision_label,
                    confidence,
                    json.dumps(probs) if probs is not None else None,
                    retakes,
                    latency_ms,
                    model_version,
                    reason,
                    int(mismatch),
                    response_ms,
                    sort_id,
                ),
            )

    @_locked
    def log_fill_level(
        self, metal_pct: int, plastic_pct: int, paper_pct: int, timestamp: str | None = None
    ) -> int:
        ts = timestamp or datetime.now(timezone.utc).isoformat(timespec="milliseconds")
        with self.conn:
            cur = self.conn.execute(
                """
                INSERT INTO fill_levels (timestamp, metal_pct, plastic_pct, paper_pct)
                VALUES (?, ?, ?, ?)
                """,
                (ts, metal_pct, plastic_pct, paper_pct),
            )
            return int(cur.lastrowid)

    @_locked
    def compute_metrics(self) -> dict[str, Any]:
        rows = self.conn.execute("SELECT * FROM sorts").fetchall()
        total = len(rows)
        labeled = [r for r in rows if r["true_label"] is not None]
        correct = sum(1 for r in labeled if r["final_bin"] == r["true_label"])
        wrong_gate = sum(
            1
            for r in labeled
            if r["final_bin"] != r["true_label"] and r["final_bin"] in ("metal", "plastic")
        )
        mismatches = sum(1 for r in rows if r["mismatch"] == 1)
        sensor_only = sum(1 for r in rows if r["metal_detected"] == 1 and r["vision_label"] != "metal")
        vision_and_sensor = sum(
            1 for r in rows if r["metal_detected"] == 1 and r["vision_label"] == "metal"
        )
        times = sorted(r["response_ms"] for r in rows if r["response_ms"] is not None)
        return {
            "response_ms_median": times[len(times) // 2] if times else None,
            "response_ms_max": times[-1] if times else None,
            "within_2s_rate": (sum(t <= 2000 for t in times) / len(times)) if times else None,
            "total_sorts": total,
            "labeled_sorts": len(labeled),
            # None, not 0.0, when nothing was labeled: no test run is not 0 % accuracy
            # (same as dashboard/server.py).
            "accuracy": (correct / len(labeled)) if labeled else None,
            "wrong_gate_rate": (wrong_gate / len(labeled)) if labeled else None,
            "vision_metal_without_sensor": mismatches,
            "sensor_metal_override": sensor_only,
            "sensor_and_vision_metal_agree": vision_and_sensor,
        }

    @_locked
    def export_sorts_csv(self, output_path: str | Path) -> Path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        rows = self.conn.execute("SELECT * FROM sorts ORDER BY id ASC").fetchall()
        headers = [
            "id",
            "timestamp",
            "item_id",
            "vision_label",
            "confidence",
            "probs_json",
            "retakes",
            "latency_ms",
            "model_version",
            "metal_detected",
            "final_bin",
            "reason",
            "mismatch",
            "true_label",
            "response_ms",
        ]
        with out.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(headers)
            for r in rows:
                writer.writerow([r[h] for h in headers])
        return out

    @_locked
    def close(self) -> None:
        self.conn.close()