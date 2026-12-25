from __future__ import annotations

import logging
import statistics
import threading
import time
from collections import deque
from typing import Callable, Protocol

import serial


class ArduinoInterface(Protocol):
    def start(self) -> None: ...
    def wait_for_metal(self, timeout: float, grace: float = 0.3) -> bool: ...
    def discard_metal(self) -> None: ...
    def send_command(self, cmd: str | None) -> bool: ...
    def get_fill_levels(self, last_bin: str | None = None) -> tuple[int, int, int]: ...
    def close(self) -> None: ...


class ArduinoLink:
    def __init__(
        self,
        port: str,
        baud_rate: int = 9600,
        reconnect_delay: float = 2.0,
        median_window: int = 3,
        on_metal_event: Callable[[], None] | None = None,
        on_fill_update: Callable[[int, int, int], None] | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self.port = port
        self.baud_rate = baud_rate
        self.reconnect_delay = reconnect_delay
        self.on_metal_event = on_metal_event
        self.on_fill_update = on_fill_update
        self.logger = logger or logging.getLogger("backend.arduino")

        self._serial: serial.Serial | None = None
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._metal_event = threading.Event()
        self._last_metal_ts = float("-inf")
        self._thread: threading.Thread | None = None

        self._metal_history: deque[int] = deque(maxlen=median_window)
        self._plastic_history: deque[int] = deque(maxlen=median_window)
        self._paper_history: deque[int] = deque(maxlen=median_window)
        self._fill_levels: tuple[int, int, int] = (0, 0, 0)

    def start(self) -> None:
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()

    def _connect(self) -> bool:
        try:
            conn = serial.Serial(self.port, self.baud_rate, timeout=0.5)
            with self._lock:
                self._serial = conn
            self.logger.info("Connected to Arduino on %s", self.port)
            return True
        except serial.SerialException as exc:
            self.logger.error("Failed to connect on %s: %s", self.port, exc)
            return False

    def _disconnect(self) -> None:
        with self._lock:
            if self._serial is not None:
                try:
                    self._serial.close()
                except serial.SerialException:
                    pass
                self._serial = None

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            if self._serial is None or not self._serial.is_open:
                if not self._connect():
                    time.sleep(self.reconnect_delay)
                    continue
            try:
                raw = self._serial.readline()
                if not raw:
                    continue
                line = raw.decode("utf-8", errors="ignore").strip()
            except (serial.SerialException, OSError) as exc:
                self.logger.error("Serial read error: %s", exc)
                self._disconnect()
                time.sleep(self.reconnect_delay)
                continue
            if not line:
                continue
            try:
                self.parse_line(line)
            except Exception:
                # A failing callback (e.g. "database is locked") must not end this
                # thread, or metal signals and fill levels stop arriving for good.
                self.logger.exception("Error while handling Arduino line %r", line)

    def parse_line(self, line: str) -> None:
        normalized = line.replace(":", ",").upper()
        parts = [p.strip() for p in normalized.split(",") if p.strip()]
        if not parts:
            return

        if parts[0] == "SENSOR" and len(parts) >= 2 and parts[1] == "METAL":
            self._last_metal_ts = time.monotonic()
            self._metal_event.set()
            if self.on_metal_event is not None:
                self.on_metal_event()
            return

        if parts[0] == "DOLULUK" and len(parts) >= 4:
            try:
                m = max(0, min(100, int(parts[1])))
                p = max(0, min(100, int(parts[2])))
                k = max(0, min(100, int(parts[3])))
            except ValueError:
                self.logger.warning("Invalid fill level payload: %s", line)
                return

            self._metal_history.append(m)
            self._plastic_history.append(p)
            self._paper_history.append(k)
            self._fill_levels = (
                int(statistics.median(self._metal_history)),
                int(statistics.median(self._plastic_history)),
                int(statistics.median(self._paper_history)),
            )
            if self.on_fill_update is not None:
                self.on_fill_update(*self._fill_levels)

    def wait_for_metal(self, timeout: float, grace: float = 0.3) -> bool:
        # A SENSOR,METAL from the last `grace` seconds still belongs to this
        # item; anything older is a previous item's and must not send this
        # one to the metal bin.
        if time.monotonic() - self._last_metal_ts <= grace:
            detected = True
        else:
            self._metal_event.clear()
            detected = self._metal_event.wait(timeout=timeout)
        self._metal_event.clear()
        self._last_metal_ts = float("-inf")  # one signal = one item
        return detected

    def discard_metal(self) -> None:
        """The last SENSOR,METAL was already given to an item (e.g. a late signal that
        corrected the previous sort): the next wait_for_metal must not count it again."""
        self._metal_event.clear()
        self._last_metal_ts = float("-inf")

    def send_command(self, cmd: str | None) -> bool:
        """Write one command. False if it did not reach the serial port."""
        if cmd is None:
            return True
        with self._lock:
            if self._serial is None or not self._serial.is_open:
                self.logger.error("Cannot send command '%s': Arduino disconnected", cmd)
                return False
            try:
                self._serial.write(f"{cmd}\n".encode("utf-8"))
                self._serial.flush()
            except (serial.SerialException, OSError) as exc:
                self.logger.error("Serial write error for '%s': %s", cmd, exc)
                return False
        return True

    def get_fill_levels(self, last_bin: str | None = None) -> tuple[int, int, int]:
        return self._fill_levels

    def close(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._disconnect()