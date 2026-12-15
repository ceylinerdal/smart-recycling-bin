"""Run the P02 analytics dashboard against a live simulated SQLite database."""

from __future__ import annotations

import json
import random
import sqlite3
import threading
import time
import webbrowser
from contextlib import closing
from datetime import datetime, timedelta, timezone
from functools import partial
from http.server import ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory

from server import DashboardHandler

SCHEMA_SQL = """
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

# Realistic scenarios matching backend/decision.py rules
SCENARIOS = [
    # (vision_label, metal_detected, final_bin, reason, mismatch, true_label, conf)
    ("plastic", 0, "plastic", "vision_plastic", 0, "plastic", 0.95),
    ("plastic", 0, "plastic", "vision_plastic", 0, "plastic", 0.92),
    ("paper", 0, "paper", "vision_paper", 0, "paper", 0.91),
    ("paper", 0, "paper", "vision_paper", 0, "paper", 0.89),
    ("metal", 1, "metal", "sensor_metal", 0, "metal", 0.96),
    ("metal", 1, "metal", "sensor_metal", 0, "metal", 0.93),
    ("plastic", 1, "metal", "sensor_metal", 0, "metal", 0.81),
    ("metal", 0, "paper", "vision_metal_without_sensor", 1, "paper", 0.77),
    ("uncertain", 0, "paper", "default_uncertain", 0, "paper", 0.62),
    (None, 1, "metal", "sensor_metal_no_vision", 0, "metal", None),
]


def _insert_event(
    conn: sqlite3.Connection,
    rng: random.Random,
    item_id: int,
    fill: dict[str, int],
    ts: str,
) -> tuple[str, str]:
    vision_label, metal_det, final_bin, reason, mismatch, true_label, base_conf = (
        rng.choice(SCENARIOS)
    )
    conf = None
    probs_json = None
    latency_ms = None
    response_ms = None

    if base_conf is not None:
        conf = round(max(0.55, min(0.99, base_conf + rng.uniform(-0.04, 0.03))), 4)
        rem = round((1.0 - conf) / 2.0, 4)
        probs = {"paper": rem, "plastic": rem, "metal": rem}
        if vision_label in probs:
            probs[vision_label] = conf
        probs_json = json.dumps(probs)
        latency_ms = round(rng.uniform(45.0, 180.0), 1)
        response_ms = round(latency_ms + rng.uniform(980.0, 1380.0), 1)

    with conn:
        conn.execute(
            """
            INSERT INTO sorts (
                timestamp, item_id, vision_label, confidence, probs_json,
                retakes, latency_ms, model_version, metal_detected,
                final_bin, reason, mismatch, true_label, response_ms
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ts,
                item_id if vision_label is not None else None,
                vision_label,
                conf,
                probs_json,
                0 if (conf or 0) > 0.85 else 1,
                latency_ms,
                "mobilenet_v3_large-demo" if vision_label is not None else None,
                metal_det,
                final_bin,
                reason,
                mismatch,
                true_label,
                response_ms,
            ),
        )
        fill[final_bin] = min(98, fill[final_bin] + rng.randint(1, 3))
        conn.execute(
            "INSERT INTO fill_levels (timestamp, metal_pct, plastic_pct, paper_pct) "
            "VALUES (?, ?, ?, ?)",
            (ts, fill["metal"], fill["plastic"], fill["paper"]),
        )
    return final_bin, reason


def main() -> None:
    rng = random.Random(2026)
    fill = {"metal": 12, "plastic": 28, "paper": 18}

    with TemporaryDirectory(prefix="p02-dashboard-demo-") as tmpdir:
        db_path = Path(tmpdir) / "demo_smartbin.db"
        with closing(sqlite3.connect(db_path)) as conn:
            conn.executescript(SCHEMA_SQL)

            # Seed 24 initial sorts so charts and metrics are immediately populated
            now = datetime.now(timezone.utc)
            for i in range(1, 25):
                ts = (now - timedelta(minutes=(25 - i) * 3)).isoformat(
                    timespec="milliseconds"
                )
                _insert_event(conn, rng, i, fill, ts)

            handler = partial(DashboardHandler, db_path=db_path)
            with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
                thread = threading.Thread(target=server.serve_forever, daemon=True)
                thread.start()
                url = f"http://127.0.0.1:{server.server_port}/dashboard"
                print("P02 Analytics Dashboard — Live Virtual Demo", flush=True)
                print(f"Open in browser: {url}", flush=True)
                print("Streaming a new sort every 3 seconds. Press Ctrl+C to stop.\n", flush=True)

                try:
                    webbrowser.open(url)
                except webbrowser.Error:
                    pass

                item_id = 25
                try:
                    while True:
                        time.sleep(3)
                        # Reset fill levels when a bin reaches 95% to simulate emptying
                        for k in fill:
                            if fill[k] >= 95:
                                fill[k] = 10
                        ts = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
                        final_bin, reason = _insert_event(conn, rng, item_id, fill, ts)
                        print(
                            f"[#{item_id}] -> {final_bin.upper():7s} ({reason}) | "
                            f"Fill P:{fill['paper']}% Pl:{fill['plastic']}% M:{fill['metal']}%",
                            flush=True,
                        )
                        item_id += 1
                except KeyboardInterrupt:
                    print("\nDemo stopped.")
                finally:
                    server.shutdown()
                    thread.join()


if __name__ == "__main__":
    main()
