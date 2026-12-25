from __future__ import annotations

import random


class FakeArduino:
    def __init__(self, force_metal: bool = False) -> None:
        self.force_metal = force_metal
        self.fill = {"metal": 10, "plastic": 15, "paper": 20}
        self.sent_commands: list[str] = []

    def start(self) -> None:
        return None

    def wait_for_metal(self, timeout: float, grace: float = 0.3) -> bool:
        return self.force_metal

    def discard_metal(self) -> None:
        return None

    def send_command(self, cmd: str | None) -> bool:
        if cmd is not None:
            self.sent_commands.append(cmd)
        return True

    def get_fill_levels(self, last_bin: str | None = None) -> tuple[int, int, int]:
        if last_bin in self.fill:
            self.fill[last_bin] = min(100, self.fill[last_bin] + random.randint(1, 5))
        return (self.fill["metal"], self.fill["plastic"], self.fill["paper"])

    def close(self) -> None:
        return None