"""Where results go. The backend chooses one sink; vision does not care which.

- CallbackSink : same Python process -> backend passes a function (simplest, fastest)
- TcpJsonSink  : separate program -> one JSON line per result over a local TCP socket
- StdoutSink   : debugging / demos
"""

from __future__ import annotations

import logging
import socket
from collections.abc import Callable
from typing import Protocol

from .types import ClassificationResult

log = logging.getLogger(__name__)


class ResultSink(Protocol):
    def send(self, result: ClassificationResult) -> None: ...


class StdoutSink:
    def send(self, result: ClassificationResult) -> None:
        print(result.to_json(), flush=True)


class CallbackSink:
    def __init__(self, fn: Callable[[ClassificationResult], None]):
        self.fn = fn

    def send(self, result: ClassificationResult) -> None:
        self.fn(result)


class TcpJsonSink:
    """Connects lazily and reconnects if the backend restarts."""

    def __init__(self, host: str = "127.0.0.1", port: int = 5055, timeout: float = 2.0):
        self.addr = (host, port)
        self.timeout = timeout
        self._sock: socket.socket | None = None

    def _connect(self) -> socket.socket:
        if self._sock is None:
            self._sock = socket.create_connection(self.addr, timeout=self.timeout)
        return self._sock

    def send(self, result: ClassificationResult) -> None:
        line = (result.to_json() + "\n").encode("utf-8")
        for attempt in (1, 2):
            try:
                self._connect().sendall(line)
                return
            except OSError as e:
                log.warning("backend not reachable (%s), attempt %d", e, attempt)
                self.close()
        log.error("result %d not delivered", result.item_id)

    def close(self) -> None:
        if self._sock is not None:
            self._sock.close()
            self._sock = None
