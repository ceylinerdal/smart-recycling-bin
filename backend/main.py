from __future__ import annotations

import argparse
import dataclasses
import importlib
import logging
import queue
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path

from backend.arduino_link import ArduinoInterface, ArduinoLink
from backend.config import BACKEND_DIR, DEFAULT_DB_PATH, BackendConfig
from backend.decision import decide
from backend.fake_arduino import FakeArduino
from backend.storage import Storage
from backend.vision_tcp import DEFAULT_TCP_PORT, VisionTcpServer

LABEL_SHORTCUTS = {"p": "paper", "l": "plastic", "m": "metal"}
REPO_DIR = BACKEND_DIR.parent
# The team's display servers; both only read the backend database.
UI_SERVERS = (
    (REPO_DIR / "ui" / "server.py", "http://127.0.0.1:8765/live"),
    (REPO_DIR / "dashboard" / "server.py", "http://127.0.0.1:8766/dashboard"),
)


def configure_logging(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("backend")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        stream_handler = logging.StreamHandler()
        formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
        file_handler.setFormatter(formatter)
        stream_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
        logger.addHandler(stream_handler)
    return logger


class SmartBinController:
    def __init__(
        self,
        config: BackendConfig,
        storage: Storage,
        arduino: ArduinoInterface,
        logger: logging.Logger,
        test_mode: bool = False,
    ) -> None:
        self.config = config
        self.storage = storage
        self.arduino = arduino
        self.logger = logger
        self.test_mode = test_mode
        self._processing_lock = threading.Lock()
        self._vision_active = threading.Event()
        self._last_metal_log_ts = 0.0
        # (sort_id, time the backend stopped waiting) of the last non-metal sort
        self._last_non_metal_sort: tuple[int, float] | None = None
        # (sort_id, time) of the last sort the metal sensor logged without a camera result
        self._last_sensor_only_sort: tuple[int, float] | None = None
        # Test-mode labels are asked on their own thread, never on the serial thread.
        self._label_queue: queue.Queue[int] = queue.Queue()
        if test_mode:
            threading.Thread(target=self._label_loop, daemon=True).start()

    def handle_vision_result(self, result) -> None:
        start = time.monotonic()
        self._vision_active.set()  # before the lock, so a metal signal now is not "unsolicited"
        with self._processing_lock:
            try:
                self._process_vision_result(result, start)
            except Exception:
                # An error with one item (e.g. "database is locked") must not stop the
                # camera pipeline: log it and go on with the next item.
                self.logger.exception(
                    "Error while handling item %s", getattr(result, "item_id", None)
                )
            finally:
                self._vision_active.clear()

    def _process_vision_result(self, result, start: float) -> None:
        metal_detected = self.arduino.wait_for_metal(
            self.config.sensor_wait_seconds, grace=self.config.early_metal_window_seconds
        )
        decision = decide(vision_label=result.label, metal_detected=metal_detected)
        if not self.arduino.send_command(decision.arduino_command) and decision.final_bin == "plastic":
            # The plastic gate never opened, so the item slid on into the paper bin.
            # (A lost K changes nothing: paper is where the ramp ends anyway.)
            decision = dataclasses.replace(
                decision, final_bin="paper", reason="plastic_command_not_sent"
            )
            self.logger.warning(
                "item=%s: P not sent (Arduino disconnected), logged as paper bin",
                result.item_id,
            )
        # vision's own time (item seen -> label) + the backend's (label -> command sent)
        response_ms = (result.latency_ms or 0.0) + (time.monotonic() - start) * 1000.0
        m_pct, p_pct, k_pct = self.arduino.get_fill_levels(last_bin=decision.final_bin)

        vision_fields = dict(
            item_id=result.item_id,
            vision_label=result.label,
            confidence=result.confidence,
            probs=result.probs,
            retakes=result.retakes,
            latency_ms=result.latency_ms,
            model_version=result.model_version,
            reason=decision.reason,
            mismatch=decision.mismatch,
            response_ms=response_ms,
        )
        early = self._last_sensor_only_sort
        self._last_sensor_only_sort = None
        attached = (
            metal_detected
            and early is not None
            and start - early[1] <= self.config.early_metal_window_seconds
        )
        if attached:
            # The item passed the metal sensor before vision answered and the sensor
            # already logged it: add the camera result to that row, add none.
            sort_id = early[0]
            self.storage.attach_vision(sort_id, **vision_fields)
        else:
            sort_id = self.storage.log_sort(
                **vision_fields,
                metal_detected=metal_detected,
                final_bin=decision.final_bin,
                timestamp=result.timestamp,
            )
        self.storage.log_fill_level(m_pct, p_pct, k_pct)
        self._last_non_metal_sort = None if metal_detected else (sort_id, time.monotonic())

        self.logger.info(
            "item=%s vision=%s(%.2f) metal=%s bin=%s mismatch=%s "
            "response=%.0fms fill=(%d,%d,%d)",
            result.item_id,
            result.label,
            result.confidence,
            metal_detected,
            decision.final_bin,
            decision.mismatch,
            response_ms,
            m_pct,
            p_pct,
            k_pct,
        )

        if self.test_mode and not attached:  # an attached row was already queued
            self._label_queue.put(sort_id)

    def handle_unsolicited_metal(self) -> None:
        if self._vision_active.is_set():
            return
        now = time.monotonic()
        if now - self._last_metal_log_ts < self.config.sensor_metal_cooldown_seconds:
            return
        self._last_metal_log_ts = now

        with self._processing_lock:
            last = self._last_non_metal_sort
            if last is not None and now - last[1] <= self.config.late_metal_window_seconds:
                # The item the camera just saw slid past the sensor after we stopped
                # waiting. The metal gate opened on its own: fix that row, add none.
                self._last_non_metal_sort = None
                # This signal is used up: without this, a next item within the early
                # grace window would be counted as metal too.
                self.arduino.discard_metal()
                self.storage.mark_late_metal(last[0])
                self.logger.warning(
                    "late metal signal: sort_id=%d moved to metal bin "
                    "(raise sensor_wait_seconds if this happens often)",
                    last[0],
                )
                return

            decision = decide(vision_label=None, metal_detected=True)
            m_pct, p_pct, k_pct = self.arduino.get_fill_levels(last_bin=decision.final_bin)
            sort_id = self.storage.log_sort(
                item_id=None,
                vision_label=None,
                confidence=None,
                probs=None,
                retakes=None,
                latency_ms=None,
                model_version=None,
                metal_detected=True,
                final_bin=decision.final_bin,
                reason=decision.reason,
                mismatch=decision.mismatch,
            )
            self.storage.log_fill_level(m_pct, p_pct, k_pct)
            self._last_sensor_only_sort = (sort_id, now)
            self.logger.info("metal_sensor_only sort_id=%d bin=%s", sort_id, decision.final_bin)

            if self.test_mode:
                self._label_queue.put(sort_id)

    def handle_fill_update(self, metal_pct: int, plastic_pct: int, paper_pct: int) -> None:
        self.storage.log_fill_level(metal_pct, plastic_pct, paper_pct)

    def _label_loop(self) -> None:
        while True:
            sort_id = self._label_queue.get()
            try:
                self._prompt_true_label(sort_id)
            except EOFError:
                return

    def _prompt_true_label(self, sort_id: int) -> None:
        raw = input(
            f"Sort #{sort_id} true label [p=paper, l=plastic, m=metal, x=skip]: "
        ).strip().lower()
        if raw in LABEL_SHORTCUTS:
            self.storage.update_true_label(sort_id, LABEL_SHORTCUTS[raw])


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=str, default=None)
    parser.add_argument("--baud", type=int, default=9600)
    parser.add_argument("--folder", type=str, default=None)
    parser.add_argument("--sensor-metal", action="store_true")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--test-mode", action="store_true")
    parser.add_argument("--export-csv", type=Path, default=None)
    parser.add_argument(
        "--tcp",
        type=int,
        nargs="?",
        const=DEFAULT_TCP_PORT,
        default=None,
        metavar="PORT",
        help="get vision results over TCP (vision runs `smartbin run --tcp`); default port 5055",
    )
    parser.add_argument(
        "--with-ui",
        action="store_true",
        help="also start the live UI (ui/server.py) and the dashboard (dashboard/server.py)",
    )
    return parser


def start_ui_servers(db_path: Path, logger: logging.Logger) -> list[subprocess.Popen]:
    procs = []
    for script, url in UI_SERVERS:
        if not script.exists():
            logger.warning("%s not found, not started", script)
            continue
        procs.append(subprocess.Popen([sys.executable, str(script), "--db", str(db_path)]))
        logger.info("Started %s -> %s", script.relative_to(REPO_DIR), url)
    time.sleep(1.0)  # let them bind their ports before the browser asks
    for proc, (_, url) in zip(procs, UI_SERVERS):
        if proc.poll() is None:
            webbrowser.open(url)
        else:
            logger.error("%s stopped at once (port in use?)", url)
    return procs


def stop_ui_servers(procs: list[subprocess.Popen]) -> None:
    for proc in procs:
        proc.terminate()
    for proc in procs:
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()


def main() -> None:
    args = build_arg_parser().parse_args()
    config = BackendConfig(
        db_path=args.db,
        serial_port=args.port,
        baud_rate=args.baud,
    )
    logger = configure_logging(config.log_path)
    storage = Storage(config.db_path)

    if args.export_csv is not None:
        out = storage.export_sorts_csv(args.export_csv)
        metrics = storage.compute_metrics()
        logger.info("Exported CSV to %s | metrics=%s", out, metrics)
        storage.close()
        return

    controller_holder: dict[str, SmartBinController] = {}

    if config.serial_port:
        arduino: ArduinoInterface = ArduinoLink(
            port=config.serial_port,
            baud_rate=config.baud_rate,
            reconnect_delay=config.reconnect_delay_seconds,
            median_window=config.fill_median_window,
            on_metal_event=lambda: controller_holder["c"].handle_unsolicited_metal(),
            on_fill_update=lambda m, p, k: controller_holder["c"].handle_fill_update(m, p, k),
            logger=logger,
        )
    else:
        arduino = FakeArduino(force_metal=args.sensor_metal)

    controller = SmartBinController(
        config=config,
        storage=storage,
        arduino=arduino,
        logger=logger,
        test_mode=args.test_mode,
    )
    controller_holder["c"] = controller

    tcp_server = None
    if args.tcp is not None:
        try:
            tcp_server = VisionTcpServer(
                "127.0.0.1", args.tcp, controller.handle_vision_result, logger
            )
        except OSError as exc:
            logger.error("Cannot listen on 127.0.0.1:%d: %s", args.tcp, exc)
            storage.close()
            raise SystemExit(1)
    else:
        importlib.import_module("computer_vision.classifier")
        smartbin_vision = importlib.import_module("smartbin_vision")

    ui_procs = start_ui_servers(config.db_path, logger) if args.with_ui else []
    arduino.start()
    try:
        if tcp_server is not None:
            logger.info(
                "Waiting for vision on 127.0.0.1:%d (in computer_vision/: "
                "smartbin run --tcp --port %d)",
                args.tcp,
                args.tcp,
            )
            tcp_server.serve_forever()
        else:
            kwargs = {"sink": smartbin_vision.CallbackSink(controller.handle_vision_result)}
            if args.folder:
                folder_cam_cls = getattr(smartbin_vision, "FolderCamera", None)
                if folder_cam_cls is None:
                    folder_cam_cls = importlib.import_module("smartbin_vision.camera").FolderCamera
                kwargs["source"] = folder_cam_cls(args.folder)
            pipe = smartbin_vision.build_pipeline(**kwargs)
            pipe.run()
    except KeyboardInterrupt:
        logger.info("Backend stopped by user")
    finally:
        if tcp_server is not None:
            tcp_server.server_close()
        stop_ui_servers(ui_procs)
        arduino.close()
        storage.close()


if __name__ == "__main__":
    main()