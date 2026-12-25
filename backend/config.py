from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

# Defaults are tied to this folder, not to where the backend is started from,
# so the UI (ui/server.py) and the backend always use the same database file.
BACKEND_DIR = Path(__file__).resolve().parent
DEFAULT_DB_PATH = BACKEND_DIR / "data" / "smartbin.db"
DEFAULT_LOG_PATH = BACKEND_DIR / "logs" / "backend.log"


@dataclass
class BackendConfig:
    db_path: Path = DEFAULT_DB_PATH
    log_path: Path = DEFAULT_LOG_PATH
    serial_port: str | None = None
    baud_rate: int = 9600
    sensor_wait_seconds: float = 1.0
    reconnect_delay_seconds: float = 2.0
    fill_median_window: int = 3
    # Must stay below the firmware's METAL_COOLDOWN_MS (1.5 s, firmware/smartbin/smartbin.ino):
    # the firmware already sends one SENSOR,METAL per item, so a longer cooldown here
    # would drop a second metal item that the firmware reported and sorted.
    sensor_metal_cooldown_seconds: float = 1.0
    # A SENSOR,METAL this soon after the backend stopped waiting still belongs
    # to that item (it slid slowly); it updates the item instead of adding one.
    late_metal_window_seconds: float = 2.0
    # A SENSOR,METAL up to this long BEFORE the camera result belongs to that item
    # (the item reached the sensor before vision answered, ~0.2 s).
    early_metal_window_seconds: float = 0.3