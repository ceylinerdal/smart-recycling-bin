"""Settings, in three layers (later wins):

1. package defaults   src/smartbin_vision/default.yaml   (shipped inside the package)
2. project overrides  <project>/configs/local.yaml        (your computer, git-ignored)
3. --config FILE      on the command line

Keeping every number (thresholds, camera index, ROI) in YAML means nobody edits code
to tune the system, and the test reports can quote the exact settings used.

<project> is found like this, so it works from the repo, from an installed wheel,
on Windows and on macOS:
    SMARTBIN_HOME environment variable, else the nearest parent folder of the current
    directory that contains configs/ or pyproject.toml, else the current directory.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

PACKAGE_DEFAULTS = Path(__file__).with_name("default.yaml")


def find_project_root() -> Path:
    env = os.environ.get("SMARTBIN_HOME")
    if env:
        return Path(env).expanduser().resolve()
    cwd = Path.cwd().resolve()
    for d in (cwd, *cwd.parents):
        if (d / "configs").is_dir() or (d / "pyproject.toml").is_file():
            return d
    return cwd


PROJECT_ROOT = find_project_root()
CONFIG_DIR = PROJECT_ROOT / "configs"


@dataclass(frozen=True)
class CameraConfig:
    index: int = 0
    width: int = 1280
    height: int = 720
    fps: int = 30
    warmup_frames: int = 10
    reconnect_tries: int = 5
    reconnect_delay_s: float = 1.0
    # None = leave the camera's own automatic setting alone.
    auto_exposure: bool | None = None
    exposure: float | None = None
    auto_white_balance: bool | None = None
    white_balance: float | None = None
    autofocus: bool | None = None
    focus: float | None = None


@dataclass(frozen=True)
class PrivacyConfig:
    face_guard: bool = True
    face_detector: str = "yunet"
    face_score_threshold: float = 0.8
    face_scope: str = "roi"
    face_margin: float = 0.25
    store_images: bool = True
    retention_days: int = 30


@dataclass(frozen=True)
class TriggerConfig:
    diff_threshold: int = 25
    min_changed_ratio: float = 0.02
    stable_frames: int = 6
    relearn_frames: int = 900
    background_alpha: float = 0.05
    swap_min_change: float = 0.3
    swap_max_similarity: float = 0.85
    min_brightness: float = 20.0
    edge_wait_frames: int = 45
    early_max_motion: float = 0.02
    swap_hold_frames: int = 90
    removed_max_ratio: float = 0.5
    light_max_gain: float = 1.5
    light_channel_tolerance: float = 0.10


@dataclass(frozen=True)
class ModelConfig:
    path: str = "models/classifier.onnx"
    input_size: int = 224
    confidence_threshold: float = 0.70
    max_retakes: int = 2
    providers: tuple[str, ...] = ("CPUExecutionProvider",)
    crop_to_item: bool = True
    class_thresholds: dict[str, float] = field(default_factory=dict)
    item_margin: float = 0.15
    tta: bool = False
    live_label_every: int = 3
    early_frames: int = 2
    early_margin: float = 0.05


@dataclass(frozen=True)
class RoiAutoConfig:
    """`smartbin roi --auto`: find the plain floor of the empty bin (floor_roi.py)."""

    frames: int = 15
    seed_size: float = 0.2
    color_tolerance: int = 12
    brightness_tolerance: int = 40
    min_fill: float = 0.97
    margin: float = 0.05
    min_area: float = 0.08
    min_brightness: float = 20.0


@dataclass(frozen=True)
class Config:
    classes: tuple[str, ...] = ("paper", "plastic", "metal")
    camera: CameraConfig = field(default_factory=CameraConfig)
    roi: tuple[float, float, float, float] = (0.2, 0.1, 0.6, 0.8)
    privacy: PrivacyConfig = field(default_factory=PrivacyConfig)
    trigger: TriggerConfig = field(default_factory=TriggerConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    roi_auto: RoiAutoConfig = field(default_factory=RoiAutoConfig)
    runtime_dir: Path = PROJECT_ROOT / "runtime"
    clutter_dirs: tuple[Path, ...] = ()


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def save_local_roi(roi: tuple[float, float, float, float], path: Path | None = None) -> Path:
    """Write `roi` into configs/local.yaml, keeping every other line and comment.

    An existing top-level `roi:` line is replaced; otherwise one is appended.
    """
    if len(roi) != 4 or not all(0.0 <= v <= 1.0 for v in roi):
        raise ValueError(f"roi must be 4 fractions between 0 and 1, got {roi}")
    path = path or CONFIG_DIR / "local.yaml"
    line = "roi: [" + ", ".join(f"{v:.3f}" for v in roi) + "]"
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    if re.search(r"(?m)^roi:.*$", text):
        text = re.sub(r"(?m)^roi:.*$", line, text, count=1)
    else:
        text = (text.rstrip("\n") + "\n\n" if text.strip() else "") + line + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def load_config(path: Path | None = None) -> Config:
    """Read package defaults, then configs/local.yaml (if present), then an explicit file."""
    raw = _read_yaml(PACKAGE_DEFAULTS)
    raw = _deep_merge(raw, _read_yaml(CONFIG_DIR / "local.yaml"))
    if path is not None:
        raw = _deep_merge(raw, _read_yaml(Path(path)))

    roi = tuple(float(v) for v in raw.get("roi", (0.2, 0.1, 0.6, 0.8)))
    if len(roi) != 4 or not all(0.0 <= v <= 1.0 for v in roi):
        raise ValueError(f"roi must be 4 fractions between 0 and 1, got {roi}")

    runtime = Path(raw.get("paths", {}).get("runtime_dir", "runtime"))
    if not runtime.is_absolute():
        runtime = PROJECT_ROOT / runtime

    model = dict(raw.get("model", {}))
    model["providers"] = tuple(model.get("providers", ModelConfig.providers))
    model["class_thresholds"] = {
        str(k): float(v) for k, v in (model.get("class_thresholds") or {}).items()
    }

    return Config(
        classes=tuple(raw.get("classes", ("paper", "plastic", "metal"))),
        camera=CameraConfig(**raw.get("camera", {})),
        roi=roi,  # type: ignore[arg-type]
        privacy=PrivacyConfig(**raw.get("privacy", {})),
        trigger=TriggerConfig(**raw.get("trigger", {})),
        model=ModelConfig(**model),
        roi_auto=RoiAutoConfig(**raw.get("roi_auto", {})),
        runtime_dir=runtime,
        clutter_dirs=tuple(
            p if p.is_absolute() else PROJECT_ROOT / p
            for p in (Path(d) for d in raw.get("paths", {}).get("clutter_dirs", []))
        ),
    )
