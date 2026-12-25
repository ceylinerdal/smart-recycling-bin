import builtins
import logging
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from backend.arduino_link import ArduinoLink
from backend.config import BackendConfig
from backend.main import SmartBinController
from backend.storage import Storage


@dataclass
class FakeResult:
    item_id: int
    label: str
    confidence: float = 0.95
    probs: dict = field(default_factory=lambda: {"paper": 0.02, "plastic": 0.95, "metal": 0.03})
    retakes: int = 0
    latency_ms: float = 30.0
    model_version: str = "test"
    timestamp: str | None = None


class LinkWithoutSerial(ArduinoLink):
    """The real ArduinoLink logic, with commands recorded instead of written."""

    def __init__(self, **kw):
        super().__init__(port="MOCK", **kw)
        self.sent: list[str] = []

    def send_command(self, cmd):
        if cmd is not None:
            self.sent.append(cmd)
        return True


def make(tmp_path: Path, test_mode: bool = False):
    config = BackendConfig(db_path=tmp_path / "t.db", sensor_wait_seconds=0.05)
    storage = Storage(config.db_path)
    holder = {}
    link = LinkWithoutSerial(on_metal_event=lambda: holder["c"].handle_unsolicited_metal())
    controller = SmartBinController(
        config, storage, link, logging.getLogger("test"), test_mode=test_mode
    )
    holder["c"] = controller
    return controller, storage, link


def sorts(storage: Storage) -> list:
    return storage.conn.execute("SELECT * FROM sorts ORDER BY id").fetchall()


def test_old_metal_signal_does_not_send_next_item_to_metal(tmp_path: Path) -> None:
    controller, storage, link = make(tmp_path)
    link.parse_line("SENSOR,METAL")  # a can the camera never reported
    time.sleep(0.4)  # older than the 0.3 s grace
    controller.handle_vision_result(FakeResult(item_id=1, label="plastic"))

    assert [r["final_bin"] for r in sorts(storage)] == ["metal", "plastic"]
    assert link.sent == ["P"]


def test_two_metal_items_further_apart_than_the_firmware_cooldown_are_two_rows(
    tmp_path: Path,
) -> None:
    # The firmware sends at most one SENSOR,METAL per 1.5 s (METAL_COOLDOWN_MS); every
    # signal it does send is a real item, so the backend must log both.
    controller, storage, link = make(tmp_path)
    link.parse_line("SENSOR,METAL")
    controller._last_metal_log_ts -= 1.6  # the first can passed the sensor 1.6 s ago
    link.parse_line("SENSOR,METAL")

    assert [r["reason"] for r in sorts(storage)] == [
        "sensor_metal_no_vision",
        "sensor_metal_no_vision",
    ]


def test_plastic_without_the_arduino_is_logged_as_paper(tmp_path: Path) -> None:
    # The real ArduinoLink with no port open: P cannot be sent, the plastic gate stays
    # shut and the item ends in the paper bin, so the row must say paper.
    config = BackendConfig(db_path=tmp_path / "t.db", sensor_wait_seconds=0.05)
    storage = Storage(config.db_path)
    link = ArduinoLink(port="MOCK")
    controller = SmartBinController(config, storage, link, logging.getLogger("test"))
    controller.handle_vision_result(FakeResult(item_id=1, label="plastic"))
    controller.handle_vision_result(FakeResult(item_id=2, label="paper"))

    assert [(r["final_bin"], r["reason"], r["vision_label"]) for r in sorts(storage)] == [
        ("paper", "plastic_command_not_sent", "plastic"),
        ("paper", "vision_paper", "paper"),
    ]


def test_metal_just_before_the_result_still_counts(tmp_path: Path) -> None:
    controller, storage, link = make(tmp_path)
    controller._vision_active.set()  # sensor fires while the result is on its way
    link.parse_line("SENSOR,METAL")
    controller._vision_active.clear()
    controller.handle_vision_result(FakeResult(item_id=1, label="metal"))
    assert sorts(storage)[-1]["final_bin"] == "metal"


def test_late_metal_updates_the_item_instead_of_adding_one(tmp_path: Path) -> None:
    controller, storage, link = make(tmp_path)
    controller.handle_vision_result(FakeResult(item_id=1, label="metal"))
    link.parse_line("SENSOR,METAL")  # arrives after the 0.05 s wait

    rows = sorts(storage)
    assert len(rows) == 1
    assert rows[0]["final_bin"] == "metal"
    assert rows[0]["reason"] == "sensor_metal_late"
    assert rows[0]["metal_detected"] == 1


def test_late_metal_signal_is_not_counted_again_for_the_next_item(tmp_path: Path) -> None:
    controller, storage, link = make(tmp_path)
    controller.handle_vision_result(FakeResult(item_id=1, label="paper"))
    link.parse_line("SENSOR,METAL")  # late: corrects item 1
    time.sleep(0.12)  # a plastic item arrives inside the 0.3 s early grace
    controller.handle_vision_result(FakeResult(item_id=2, label="plastic"))

    rows = sorts(storage)
    assert [(r["item_id"], r["final_bin"], r["reason"]) for r in rows] == [
        (1, "metal", "sensor_metal_late"),
        (2, "plastic", "vision_plastic"),
    ]
    assert link.sent == ["K", "P"]


def test_test_mode_label_prompt_does_not_block_the_serial_thread(tmp_path, monkeypatch) -> None:
    answer = threading.Event()

    def slow_input(prompt: str) -> str:
        answer.wait(timeout=5)  # the operator has not typed yet
        return "m"

    monkeypatch.setattr(builtins, "input", slow_input)
    controller, storage, link = make(tmp_path, test_mode=True)

    t = time.monotonic()
    link.parse_line("SENSOR,METAL")  # runs on the serial thread in real use
    assert time.monotonic() - t < 1.0  # returned without waiting for the operator
    link.parse_line("DOLULUK,10,20,30")  # serial reading goes on
    assert link.get_fill_levels() == (10, 20, 30)

    answer.set()
    for _ in range(50):
        if sorts(storage)[0]["true_label"] == "metal":
            break
        time.sleep(0.02)
    assert sorts(storage)[0]["true_label"] == "metal"


def test_response_time_is_logged(tmp_path: Path) -> None:
    controller, storage, _ = make(tmp_path)
    controller.handle_vision_result(FakeResult(item_id=1, label="paper", latency_ms=30.0))
    response_ms = sorts(storage)[0]["response_ms"]
    # vision's 30 ms + the backend's 50 ms wait for the metal sensor
    assert 30.0 + 40 <= response_ms < 30.0 + 1000
    metrics = storage.compute_metrics()
    assert metrics["response_ms_median"] == response_ms
    assert metrics["within_2s_rate"] == 1.0
    # nothing was labeled in --test-mode: no accuracy, rather than 0 %
    assert metrics["accuracy"] is None
    assert metrics["wrong_gate_rate"] is None


def test_metal_just_before_the_result_is_one_row_not_two(tmp_path: Path) -> None:
    controller, storage, link = make(tmp_path)
    link.parse_line("SENSOR,METAL")  # the can reaches the sensor before vision answers
    time.sleep(0.1)
    controller.handle_vision_result(FakeResult(item_id=1, label="metal"))

    rows = sorts(storage)
    assert len(rows) == 1
    assert rows[0]["final_bin"] == "metal"
    assert rows[0]["vision_label"] == "metal"
    assert rows[0]["reason"] == "sensor_metal"
    assert rows[0]["response_ms"] is not None


def test_an_error_with_one_item_does_not_stop_the_next(tmp_path: Path, monkeypatch) -> None:
    import sqlite3

    controller, storage, link = make(tmp_path)
    real_log_sort = storage.log_sort
    calls = []

    def flaky_log_sort(**kw):
        calls.append(kw["item_id"])
        if len(calls) == 1:
            raise sqlite3.OperationalError("database is locked")
        return real_log_sort(**kw)

    monkeypatch.setattr(storage, "log_sort", flaky_log_sort)
    controller.handle_vision_result(FakeResult(item_id=1, label="plastic"))  # must not raise
    controller.handle_vision_result(FakeResult(item_id=2, label="plastic"))
    assert [r["item_id"] for r in sorts(storage)] == [2]
    assert link.sent == ["P", "P"]  # both items were still sorted
