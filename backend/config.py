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
    # A SENSOR,METAL this soon after the backend stopped waiting still belongs
    # to that item (it slid slowly); it updates the item instead of adding one.
    late_metal_window_seconds: float = 2.0
    # A SENSOR,METAL up to this long BEFORE the camera result belongs to that item
    # (the item reached the sensor before vision answered, ~0.2 s).
    early_metal_window_seconds: float = 0.3