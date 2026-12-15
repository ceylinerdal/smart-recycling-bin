"""Unit tests for the P02 analytics dashboard server."""

from __future__ import annotations

import csv
import io
import json
import sqlite3
import sys
import threading
import unittest
import urllib.error
import urllib.request
from functools import partial
from http.server import ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory

DASHBOARD_DIR = Path(__file__).resolve().parents[1]
if str(DASHBOARD_DIR) not in sys.path:
    sys.path.insert(0, str(DASHBOARD_DIR))

import server as dashboard_server  # noqa: E402


def _create_sample_db(db_path: Path) -> None:
    conn = sqlite3.connect(db_path)
    with conn:
        conn.executescript(
            """
            CREATE TABLE sorts (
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
            CREATE TABLE fill_levels (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                metal_pct INTEGER NOT NULL,
                plastic_pct INTEGER NOT NULL,
                paper_pct INTEGER NOT NULL
            );
            """
        )
        conn.executemany(
            """
            INSERT INTO sorts (
                timestamp, item_id, vision_label, confidence, probs_json,
                retakes, latency_ms, model_version, metal_detected,
                final_bin, reason, mismatch, true_label, response_ms
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                ("2026-12-15T10:00:00.000+00:00", 1, "plastic", 0.95, '{"plastic": 0.95, "paper": 0.03, "metal": 0.02}', 0, 80.0, "v1", 0, "plastic", "vision_plastic", 0, "plastic", 1120.0),
                ("2026-12-15T10:01:00.000+00:00", 2, "metal", 0.92, '{"metal": 0.92, "paper": 0.05, "plastic": 0.03}', 0, 75.0, "v1", 1, "metal", "sensor_metal", 0, "metal", 1050.0),
                ("2026-12-15T10:02:00.000+00:00", 3, "metal", 0.78, '{"metal": 0.78, "paper": 0.14, "plastic": 0.08}', 1, 90.0, "v1", 0, "paper", "vision_metal_without_sensor", 1, "paper", 1210.0),
                ("2026-12-15T10:03:00.000+00:00", 4, "plastic", 0.84, '{"plastic": 0.84, "metal": 0.10, "paper": 0.06}', 0, 85.0, "v1", 1, "metal", "sensor_metal", 0, "plastic", 2200.0),
            ],
        )
        conn.execute(
            "INSERT INTO fill_levels (timestamp, metal_pct, plastic_pct, paper_pct) "
            "VALUES ('2026-12-15T10:03:00.000+00:00', 40, 88, 25)"
        )
    conn.close()


class DashboardTests(unittest.TestCase):
    def test_query_overview_metrics_and_fill(self) -> None:
        with TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "smartbin.db"
            _create_sample_db(db_path)

            data = dashboard_server.query_overview(db_path)
            self.assertEqual(data["counts"], {"total": 4, "paper": 1, "plastic": 1, "metal": 2})
            m = data["metrics"]
            self.assertEqual(m["total_sorts"], 4)
            self.assertEqual(m["labeled_sorts"], 4)
            self.assertAlmostEqual(m["accuracy"], 0.75)
            self.assertAlmostEqual(m["wrong_gate_rate"], 0.25)
            self.assertEqual(m["vision_metal_without_sensor"], 1)
            self.assertEqual(m["sensor_metal_override"], 1)
            self.assertEqual(m["sensor_and_vision_metal_agree"], 1)
            self.assertEqual(m["response_ms_max"], 2200.0)
            self.assertAlmostEqual(m["within_2s_rate"], 0.75)
            self.assertEqual(data["fill_levels"]["latest"]["plastic_pct"], 88)
            first_recent = data["recent_sorts"][0]
            self.assertIn("probs_json", first_recent)
            self.assertEqual(first_recent["model_version"], "v1")
            self.assertEqual(first_recent["retakes"], 0)

    def test_http_endpoints_and_csv_export(self) -> None:
        with TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "smartbin.db"
            _create_sample_db(db_path)

            handler = partial(dashboard_server.DashboardHandler, db_path=db_path)
            with ThreadingHTTPServer(("127.0.0.1", 0), handler) as httpd:
                thread = threading.Thread(target=httpd.serve_forever, daemon=True)
                thread.start()
                base = f"http://127.0.0.1:{httpd.server_port}"
                try:
                    with urllib.request.urlopen(f"{base}/api/overview") as resp:
                        self.assertEqual(resp.status, 200)
                        payload = json.loads(resp.read().decode("utf-8"))
                        self.assertEqual(payload["counts"]["total"], 4)

                    with urllib.request.urlopen(f"{base}/api/export/sorts.csv") as resp:
                        self.assertEqual(resp.status, 200)
                        rows = list(csv.reader(io.StringIO(resp.read().decode("utf-8"))))
                        self.assertEqual(rows[0], dashboard_server.CSV_SORT_HEADERS)
                        self.assertEqual(len(rows), 5)

                    with urllib.request.urlopen(f"{base}/api/export/fill_levels.csv") as resp:
                        self.assertEqual(resp.status, 200)
                        rows = list(csv.reader(io.StringIO(resp.read().decode("utf-8"))))
                        self.assertEqual(rows[0], dashboard_server.CSV_FILL_HEADERS)
                        self.assertEqual(len(rows), 2)
                finally:
                    httpd.shutdown()
                    thread.join()

    def test_missing_database_returns_503(self) -> None:
        with TemporaryDirectory() as tmp:
            missing_db = Path(tmp) / "does_not_exist.db"
            handler = partial(dashboard_server.DashboardHandler, db_path=missing_db)
            with ThreadingHTTPServer(("127.0.0.1", 0), handler) as httpd:
                thread = threading.Thread(target=httpd.serve_forever, daemon=True)
                thread.start()
                base = f"http://127.0.0.1:{httpd.server_port}"
                try:
                    with self.assertRaises(urllib.error.HTTPError) as ctx:
                        urllib.request.urlopen(f"{base}/api/overview")
                    self.assertEqual(ctx.exception.code, 503)
                finally:
                    httpd.shutdown()
                    thread.join()


if __name__ == "__main__":
    unittest.main()
