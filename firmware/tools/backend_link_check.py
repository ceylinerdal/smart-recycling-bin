"""Check the smartbin firmware against the backend's own serial class.

Run from the repository root, with smartbin.ino on the board and nothing
else holding the port:

    python firmware/tools/backend_link_check.py COM3

It opens the port with backend.arduino_link.ArduinoLink (Tolgahan's code,
unchanged), prints every raw line, waits for a few DOLULUK updates, then
sends K and P the way the backend would and shows the answers.
"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from backend.arduino_link import ArduinoLink  # noqa: E402


class EchoLink(ArduinoLink):
    """ArduinoLink that also prints the raw lines it would normally ignore."""

    def parse_line(self, line: str) -> None:
        print(f"<- {line}")
        super().parse_line(line)


def main() -> None:
    port = sys.argv[1] if len(sys.argv) > 1 else "COM3"
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    fills: list[tuple[int, int, int]] = []
    link = EchoLink(
        port=port,
        on_metal_event=lambda: print("   backend callback: metal event"),
        on_fill_update=lambda m, p, k: fills.append((m, p, k)),
    )
    link.start()

    deadline = time.monotonic() + 10
    while len(fills) < 3 and time.monotonic() < deadline:
        time.sleep(0.1)
    print(f"   fill updates parsed by the backend: {fills}")
    print(f"   get_fill_levels() (median) = {link.get_fill_levels()}")

    for cmd in ("K", "P"):
        print(f"-> {cmd}")
        link.send_command(cmd)
        time.sleep(2.5)

    print("   waiting 3 s for SENSOR,METAL (none expected without the sensor)")
    print(f"   wait_for_metal(3) = {link.wait_for_metal(3)}")
    link.close()
    print("done")


if __name__ == "__main__":
    main()
