"""Serve the P02 Smart Recycling Bin analytics dashboard (read-only SQLite)."""

from __future__ import annotations

import argparse
import csv
import io
import json
import sqlite3
from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

DASHBOARD_DIR = Path(__file__).resolve().parent
REPO_DIR = DASHBOARD_DIR.parent
DEFAULT_DB = REPO_DIR / "backend" / "data" / "smartbin.db"

ASSETS = {
    "/dashboard": ("index.html", "text/html"),
    "/index.html": ("index.html", "text/html"),
    "/styles.css": ("styles.css", "text/css"),
    "/app.js": ("app.js", "text/javascript"),
}

CSV_SORT_HEADERS = [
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

CSV_FILL_HEADERS = ["id", "timestamp", "metal_pct", "plastic_pct", "paper_pct"]


def _open_ro(db_path: Path) -> sqlite3.Connection:
    """Open a short-lived read-only SQLite connection so the backend never blocks."""
    conn = sqlite3.connect(
        db_path.resolve().as_uri() + "?mode=ro",
        uri=True,
        timeout=0.5,
    )
    conn.row_factory = sqlite3.Row
    return conn


def _table_columns(conn: sqlite3.Connection, table: str) -> set[str]:
    rows = conn.execute(f"PRAGMA table_info({table})").fetchall()
    return {r["name"] for r in rows}


def _row_val(row: sqlite3.Row, col: str, cols: set[str], default: Any = None) -> Any:
    return row[col] if col in cols else default


def query_overview(db_path: Path, recent_limit: int = 100) -> dict[str, Any]:
    """Read sorts and fill_levels from SQLite and compute dashboard metrics."""
    with closing(_open_ro(db_path)) as conn:
        sort_cols = _table_columns(conn, "sorts")
        if not sort_cols:
            raise sqlite3.OperationalError("sorts table not found")

        rows = conn.execute("SELECT * FROM sorts ORDER BY id ASC").fetchall()

        fill_cols = _table_columns(conn, "fill_levels")
        fill_rows = (
            conn.execute(
                "SELECT id, timestamp, metal_pct, plastic_pct, paper_pct "
                "FROM fill_levels ORDER BY id DESC LIMIT 30"
            ).fetchall()
            if fill_cols
            else []
        )

    total = len(rows)
    counts = {"paper": 0, "plastic": 0, "metal": 0}
    reason_counts: Counter[str] = Counter()

    labeled = []
    correct = 0
    wrong_gate = 0
    mismatches = 0
    sensor_only = 0
    vision_and_sensor = 0
    response_times: list[float] = []
    latencies: list[float] = []
    confidences: list[float] = []

    accuracy_series: list[dict[str, Any]] = []
    response_series: list[dict[str, Any]] = []

    cum_labeled = 0
    cum_correct = 0

    for r in rows:
        final_bin = _row_val(r, "final_bin", sort_cols, "")
        if final_bin in counts:
            counts[final_bin] += 1

        reason = _row_val(r, "reason", sort_cols, "unknown") or "unknown"
        reason_counts[reason] += 1

        metal_det = int(_row_val(r, "metal_detected", sort_cols, 0) or 0)
        vision_label = _row_val(r, "vision_label", sort_cols)
        mismatch = int(_row_val(r, "mismatch", sort_cols, 0) or 0)
        true_label = _row_val(r, "true_label", sort_cols)
        resp_ms = _row_val(r, "response_ms", sort_cols)
        lat_ms = _row_val(r, "latency_ms", sort_cols)
        conf = _row_val(r, "confidence", sort_cols)
        ts = _row_val(r, "timestamp", sort_cols, "")
        sort_id = _row_val(r, "id", sort_cols)

        if mismatch == 1:
            mismatches += 1
        if metal_det == 1 and vision_label != "metal":
            sensor_only += 1
        if metal_det == 1 and vision_label == "metal":
            vision_and_sensor += 1

        if conf is not None:
            confidences.append(float(conf))
        if lat_ms is not None:
            latencies.append(float(lat_ms))
        if resp_ms is not None:
            val = float(resp_ms)
            response_times.append(val)
            response_series.append(
                {
                    "id": sort_id,
                    "timestamp": ts,
                    "response_ms": round(val, 1),
                    "final_bin": final_bin,
                }
            )

        if true_label is not None and true_label != "":
            labeled.append(r)
            cum_labeled += 1
            if final_bin == true_label:
                correct += 1
                cum_correct += 1
            elif final_bin in ("metal", "plastic"):
                wrong_gate += 1
            accuracy_series.append(
                {
                    "id": sort_id,
                    "timestamp": ts,
                    "accuracy": round((cum_correct / cum_labeled) * 100.0, 1),
                    "labeled_count": cum_labeled,
                }
            )

    sorted_times = sorted(response_times)
    resp_median = (
        round(sorted_times[len(sorted_times) // 2], 1) if sorted_times else None
    )
    resp_max = round(sorted_times[-1], 1) if sorted_times else None
    within_2s = (
        round(sum(1 for t in sorted_times if t <= 2000.0) / len(sorted_times), 4)
        if sorted_times
        else None
    )

    recent_slice = list(reversed(rows[-recent_limit:]))
    recent_sorts = [
        {
            "id": _row_val(r, "id", sort_cols),
            "timestamp": _row_val(r, "timestamp", sort_cols),
            "item_id": _row_val(r, "item_id", sort_cols),
            "vision_label": _row_val(r, "vision_label", sort_cols),
            "confidence": _row_val(r, "confidence", sort_cols),
            "probs_json": _row_val(r, "probs_json", sort_cols),
            "retakes": _row_val(r, "retakes", sort_cols),
            "latency_ms": _row_val(r, "latency_ms", sort_cols),
            "model_version": _row_val(r, "model_version", sort_cols),
            "metal_detected": bool(_row_val(r, "metal_detected", sort_cols, 0)),
            "final_bin": _row_val(r, "final_bin", sort_cols),
            "reason": _row_val(r, "reason", sort_cols),
            "mismatch": bool(_row_val(r, "mismatch", sort_cols, 0)),
            "true_label": _row_val(r, "true_label", sort_cols),
            "response_ms": _row_val(r, "response_ms", sort_cols),
        }
        for r in recent_slice
    ]

    latest_fill = None
    if fill_rows:
        f0 = fill_rows[0]
        latest_fill = {
            "timestamp": f0["timestamp"],
            "metal_pct": f0["metal_pct"],
            "plastic_pct": f0["plastic_pct"],
            "paper_pct": f0["paper_pct"],
        }

    fill_history = [
        {
            "timestamp": f["timestamp"],
            "metal_pct": f["metal_pct"],
            "plastic_pct": f["plastic_pct"],
            "paper_pct": f["paper_pct"],
        }
        for f in reversed(fill_rows)
    ]

    return {
        "status": "ok",
        "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "counts": {
            "total": total,
            "paper": counts["paper"],
            "plastic": counts["plastic"],
            "metal": counts["metal"],
        },
        "metrics": {
            "total_sorts": total,
            "labeled_sorts": len(labeled),
            "accuracy": (correct / len(labeled)) if labeled else None,
            "wrong_gate_rate": (wrong_gate / len(labeled)) if labeled else None,
            "vision_metal_without_sensor": mismatches,
            "sensor_metal_override": sensor_only,
            "sensor_and_vision_metal_agree": vision_and_sensor,
            "response_ms_median": resp_median,
            "response_ms_max": resp_max,
            "within_2s_rate": within_2s,
            "avg_confidence": (
                round(sum(confidences) / len(confidences), 4) if confidences else None
            ),
            "avg_latency_ms": (
                round(sum(latencies) / len(latencies), 1) if latencies else None
            ),
        },
        "fill_levels": {
            "latest": latest_fill,
            "history": fill_history,
        },
        "reasons": [
            {"reason": reason, "count": count}
            for reason, count in reason_counts.most_common()
        ],
        "response_series": response_series[-30:],
        "accuracy_series": accuracy_series[-30:],
        "recent_sorts": recent_sorts,
    }


def export_table_csv(db_path: Path, table: str) -> bytes:
    """Export sorts or fill_levels as UTF-8 CSV bytes."""
    if table not in ("sorts", "fill_levels"):
        raise ValueError(f"Unsupported table: {table}")

    headers = CSV_SORT_HEADERS if table == "sorts" else CSV_FILL_HEADERS
    with closing(_open_ro(db_path)) as conn:
        cols = _table_columns(conn, table)
        if not cols:
            raise sqlite3.OperationalError(f"{table} table not found")
        rows = conn.execute(f"SELECT * FROM {table} ORDER BY id ASC").fetchall()

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(headers)
    for r in rows:
        writer.writerow([r[h] if h in cols else "" for h in headers])
    return buf.getvalue().encode("utf-8")


class DashboardHandler(BaseHTTPRequestHandler):
    def __init__(self, *args, db_path: Path, **kwargs):
        self.db_path = db_path
        super().__init__(*args, **kwargs)

    def reply(
        self,
        status: int,
        content_type: str,
        data: bytes,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        if extra_headers:
            for key, val in extra_headers.items():
                self.send_header(key, val)
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self) -> None:
        path = urlsplit(self.path).path

        if path == "/":
            self.send_response(302)
            self.send_header("Location", "/dashboard")
            self.end_headers()
            return

        if path == "/api/overview":
            try:
                payload = query_overview(self.db_path)
            except sqlite3.Error:
                self.reply(
                    503,
                    "application/json; charset=utf-8",
                    b'{"error":"database_unavailable"}',
                )
                return
            self.reply(
                200,
                "application/json; charset=utf-8",
                json.dumps(payload).encode("utf-8"),
            )
            return

        if path == "/api/export/sorts.csv":
            try:
                csv_bytes = export_table_csv(self.db_path, "sorts")
            except sqlite3.Error:
                self.reply(
                    503,
                    "application/json; charset=utf-8",
                    b'{"error":"database_unavailable"}',
                )
                return
            self.reply(
                200,
                "text/csv; charset=utf-8",
                csv_bytes,
                {"Content-Disposition": 'attachment; filename="smartbin_sorts.csv"'},
            )
            return

        if path == "/api/export/fill_levels.csv":
            try:
                csv_bytes = export_table_csv(self.db_path, "fill_levels")
            except sqlite3.Error:
                self.reply(
                    503,
                    "application/json; charset=utf-8",
                    b'{"error":"database_unavailable"}',
                )
                return
            self.reply(
                200,
                "text/csv; charset=utf-8",
                csv_bytes,
                {
                    "Content-Disposition": 'attachment; filename="smartbin_fill_levels.csv"'
                },
            )
            return

        if path in ASSETS:
            filename, content_type = ASSETS[path]
            self.reply(
                200,
                f"{content_type}; charset=utf-8",
                (DASHBOARD_DIR / filename).read_bytes(),
            )
            return

        self.send_error(404)

    def log_request(self, code="-", size="-") -> None:
        if urlsplit(self.path).path != "/api/overview":
            super().log_request(code, size)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args()

    handler = partial(DashboardHandler, db_path=args.db)
    try:
        with ThreadingHTTPServer((args.host, args.port), handler) as server:
            display_host = "127.0.0.1" if args.host == "0.0.0.0" else args.host
            print(
                f"Dashboard: http://{display_host}:{server.server_port}/dashboard",
                flush=True,
            )
            print(f"Database:  {args.db}", flush=True)
            print("Press Ctrl+C to stop.", flush=True)
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    except OSError as error:
        parser.exit(1, f"Could not start the dashboard server: {error}\n")


if __name__ == "__main__":
    main()
