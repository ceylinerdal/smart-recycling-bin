"""Serve the laptop UI and a read-only view of the team backend's latest decision."""

import argparse
import json
import sqlite3
from contextlib import closing
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

UI_DIR = Path(__file__).resolve().parent
REPO_DIR = UI_DIR.parent
DEFAULT_DB = REPO_DIR / "backend" / "data" / "smartbin.db"
DEFAULT_VISION_LOG = REPO_DIR / "computer_vision" / "runtime" / "results.jsonl"

ASSETS = {
    "/live": ("index.html", "text/html"),
    "/index.html": ("index.html", "text/html"),
    "/styles.css": ("styles.css", "text/css"),
    "/feedback.js": ("feedback.js", "text/javascript"),
    "/app.js": ("app.js", "text/javascript"),
}


def latest_decision(db_path):
    """Use a short-lived reader so the backend can keep writing sorting records."""
    with closing(sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro",
                                 uri=True, timeout=0.5)) as db:
        db.row_factory = sqlite3.Row
        row = db.execute(
            "SELECT id, item_id, timestamp, final_bin, reason "
            "FROM sorts ORDER BY id DESC LIMIT 1"
        ).fetchone()
        return dict(row) if row else None


def latest_vision_event(path):
    """Read completed JSONL records only. Images and scores stay in the vision module."""
    try:
        with path.open("rb") as log:
            end = log.seek(0, 2)
            start = max(0, end - 8192)
            log.seek(start)
            if start:
                log.readline(8192)  # skip the first, possibly incomplete record
            lines = log.read(8192).split(b"\n")[:-1]
    except OSError:
        return None

    for line in reversed(lines):
        try:
            record = json.loads(line)
        except (ValueError, UnicodeDecodeError):
            continue
        if isinstance(record, dict) and isinstance(record.get("item_id"), int):
            if isinstance(record.get("timestamp"), str):
                return {"item_id": record["item_id"], "timestamp": record["timestamp"]}
    return None


class UIHandler(BaseHTTPRequestHandler):
    def __init__(self, *args, db_path, vision_log, **kwargs):
        self.db_path = db_path
        self.vision_log = vision_log
        super().__init__(*args, **kwargs)

    def reply(self, status, content_type, data):
        self.send_response(status)
        self.send_header("Content-Type", content_type + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass  # the browser closed this request

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/":
            self.send_response(302)
            self.send_header("Location", "/live")
            self.end_headers()
            return
        if path == "/api/status":
            vision = latest_vision_event(self.vision_log)
            try:
                latest = latest_decision(self.db_path)
            except sqlite3.Error:
                self.reply(503, "application/json", b'{"error":"database_unavailable"}')
                return
            data = json.dumps({"vision": vision, "latest": latest}).encode("utf-8")
            self.reply(200, "application/json", data)
            return
        if path in ASSETS:
            filename, content_type = ASSETS[path]
            self.reply(200, content_type, (UI_DIR / filename).read_bytes())
            return
        self.send_error(404)

    def log_request(self, code="-", size="-"):
        if urlsplit(self.path).path != "/api/status":
            super().log_request(code, size)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--vision-log", type=Path, default=DEFAULT_VISION_LOG)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    handler = partial(UIHandler, db_path=args.db, vision_log=args.vision_log)
    try:
        with ThreadingHTTPServer(("127.0.0.1", args.port), handler) as server:
            print(f"Live view: http://127.0.0.1:{server.server_port}/live", flush=True)
            print("Press Ctrl+C to stop.", flush=True)
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    except OSError as error:
        parser.exit(1, f"Could not start the UI server: {error}\n")


if __name__ == "__main__":
    main()
