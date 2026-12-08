from backend.arduino_link import ArduinoLink


def test_parse_metal_and_fill_levels() -> None:
    metal_hits = []
    fill_updates = []

    link = ArduinoLink(
        port="MOCK",
        median_window=3,
        on_metal_event=lambda: metal_hits.append(True),
        on_fill_update=lambda m, p, k: fill_updates.append((m, p, k)),
    )

    link.parse_line("SENSOR,METAL")
    assert len(metal_hits) == 1
    assert link.wait_for_metal(timeout=0.01) is True
    assert link.wait_for_metal(timeout=0.01) is False

    link.parse_line("DOLULUK,20,30,40")
    link.parse_line("DOLULUK,99,30,40")
    link.parse_line("DOLULUK,22,32,42")
    assert link.get_fill_levels() == (22, 30, 40)
    assert len(fill_updates) == 3

def test_read_thread_survives_an_error_in_a_callback() -> None:
    import sqlite3
    import time

    class FakeSerial:
        is_open = True

        def __init__(self) -> None:
            self.lines = [b"DOLULUK,10,20,30\n", b"DOLULUK,11,21,31\n", b"SENSOR,METAL\n"]

        def readline(self) -> bytes:
            time.sleep(0.01)
            return self.lines.pop(0) if self.lines else b""

        def close(self) -> None:
            pass

    seen = []

    def failing_fill(m, p, k):
        seen.append("fill")
        raise sqlite3.OperationalError("database is locked")

    link = ArduinoLink(
        port="MOCK", on_fill_update=failing_fill, on_metal_event=lambda: seen.append("metal")
    )
    link._serial = FakeSerial()
    link.start()
    try:
        time.sleep(0.3)
        assert link._thread.is_alive()
        assert seen == ["fill", "fill", "metal"]  # kept reading after each error
    finally:
        link._serial.is_open = False
        link.close()
