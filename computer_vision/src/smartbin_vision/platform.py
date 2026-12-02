"""Everything that differs between Windows and macOS lives here, so no other module
needs `if sys.platform == ...`.

- Camera backend: Windows -> DirectShow (opens fast, stable indices),
  macOS -> AVFoundation, Linux / Raspberry Pi -> V4L2.
- Torch device: CUDA (Windows PC with NVIDIA GPU) -> MPS (Apple Silicon) -> CPU.
- DataLoader workers: 0 by default. Windows starts worker processes with "spawn",
  which breaks easily in notebooks; 0 is safe everywhere and fast enough for our dataset.
"""

from __future__ import annotations

import sys

import cv2

IS_WINDOWS = sys.platform.startswith("win")
IS_MACOS = sys.platform == "darwin"
IS_LINUX = sys.platform.startswith("linux")


def camera_backend() -> int:
    if IS_WINDOWS:
        return cv2.CAP_DSHOW
    if IS_MACOS:
        return cv2.CAP_AVFOUNDATION
    if IS_LINUX:
        return cv2.CAP_V4L2
    return cv2.CAP_ANY


def camera_permission_hint() -> str:
    if IS_MACOS:
        return (
            "macOS: System Settings > Privacy & Security > Camera, allow your Terminal / "
            "VS Code / Jupyter, then restart it."
        )
    if IS_WINDOWS:
        return (
            "Windows: Settings > Privacy & security > Camera, turn on 'Let desktop apps "
            "access your camera'. Close Teams/Zoom if they hold the camera."
        )
    return "Linux: check that your user is in the 'video' group."


def best_torch_device() -> str:
    """Pick the fastest available device. Imports torch lazily (training extra only)."""
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def default_num_workers() -> int:
    return 0
