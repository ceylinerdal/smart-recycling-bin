from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass
class BackendConfig:
    db_path: Path = Path("backend/data/smartbin.db")
    log_path: Path = Path("backend/logs/backend.log")
    serial_port: str | None = None
    baud_rate: int = 9600
    sensor_wait_seconds: float = 1.0
    reconnect_delay_seconds: float = 2.0
    fill_median_window: int = 3
    sensor_metal_cooldown_seconds: float = 2.0