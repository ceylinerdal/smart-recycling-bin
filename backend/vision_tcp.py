"""Vision results over TCP (contract option B, computer_vision/docs/backend_contract.md §2).

The backend is the server. Vision runs as its own program and connects as a client:

    smartbin run --tcp --port 5055          (inside computer_vision/)

One UTF-8 JSON object per line. Each valid line becomes a result object with the same
attributes as vision's ClassificationResult, so the controller handles it exactly like an
in-process result (option A).
"""

from __future__ import annotations

import json
import logging
import socketserver
import threading
from types import SimpleNamespace
from typing import Callable

DEFAULT_TCP_PORT = 5055


def parse_message(line: str | bytes) -> SimpleNamespace:
    """One contract message -> result object. Raises ValueError if it is not usable."""
    try:
        msg = json.loads(line)
    except (ValueError, UnicodeDecodeError) as exc:
        raise ValueError(f"not JSON: {exc}") from exc
    if not isinstance(msg, dict):
        raise ValueError("not a JSON object")

    def number(key: str) -> float | None:
        val = msg.get(key)
        if val is None:
            return None
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise ValueError(f"'{key}' is not a number")
        return float(val)

    item_id = msg.get("item_id")
    if isinstance(item_id, bool) or not isinstance(item_id, int):
        raise ValueError("'item_id' is missing or not an integer")
    label = msg.get("label")
    if not isinstance(label, str) or not label:
        raise ValueError("'label' is missing or not a string")
    confidence = number("confidence")
    if confidence is None:
        raise ValueError("'confidence' is missing")
    probs = msg.get("probs")
    if probs is not None and not isinstance(probs, dict):
        raise ValueError("'probs' is not an object")
    retakes = msg.get("retakes")
    if retakes is not None and (isinstance(retakes, bool) or not isinstance(retakes, int)):
        raise ValueError("'retakes' is not an integer")

    return SimpleNamespace(
        item_id=item_id,
        label=label,
        confidence=confidence,
        probs=probs,
        retakes=retakes,
        latency_ms=number("latency_ms"),
        model_version=msg.get("model_version"),
        timestamp=msg.get("timestamp"),
    )


class _Handler(socketserver.StreamRequestHandler):
    def handle(self) -> None:
        server: VisionTcpServer = self.server  # type: ignore[assignment]
        server.logger.info("Vision connected from %s:%d", *self.client_address[:2])
        for raw in self.rfile:
            if not raw.strip():
                continue
            try:
                result = parse_message(raw)
            except ValueError as exc:
                server.logger.warning("Ignored vision message (%s): %r", exc, raw[:200])
                continue
            # One connection = one vision program: its items are handled in order.
            server.on_result(result)
        server.logger.info("Vision disconnected")


class VisionTcpServer(socketserver.ThreadingTCPServer):
    daemon_threads = True

    def __init__(
        self,
        host: str,
        port: int,
        on_result: Callable[[SimpleNamespace], None],
        logger: logging.Logger | None = None,
    ) -> None:
        self.on_result = on_result
        self.logger = logger or logging.getLogger("backend.vision_tcp")
        super().__init__((host, port), _Handler)

    def start_background(self) -> threading.Thread:
        thread = threading.Thread(target=self.serve_forever, daemon=True)
        thread.start()
        return thread
