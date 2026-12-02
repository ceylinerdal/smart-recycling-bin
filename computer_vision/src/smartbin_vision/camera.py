"""Camera sources.

Every source follows the same small interface (`FrameSource`), so the rest of the code
does not care whether frames come from the real USB webcam or from a folder of photos.
`FolderCamera` lets you develop and test the whole pipeline without the bin hardware.
"""

from __future__ import annotations

import logging
import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from .config import CameraConfig
from .io_utils import imread
from .platform import camera_backend, camera_permission_hint

log = logging.getLogger(__name__)

Frame = np.ndarray  # BGR image, shape (H, W, 3), dtype uint8


class FrameSource(Protocol):
    def read(self) -> Frame | None: ...
    def release(self) -> None: ...


class OpenCVCamera:
    """Real webcam via OpenCV. Use as a context manager so the camera is always released."""

    def __init__(self, cfg: CameraConfig):
        self.cfg = cfg
        self._cap: cv2.VideoCapture | None = None

    def open(self) -> OpenCVCamera:
        cap = cv2.VideoCapture(self.cfg.index, camera_backend())
        if not cap.isOpened():
            cap = cv2.VideoCapture(self.cfg.index)  # fall back to OpenCV's default backend
        if not cap.isOpened():
            raise RuntimeError(
                f"Camera {self.cfg.index} could not be opened. Run 'smartbin cameras' to list "
                f"indices. {camera_permission_hint()}"
            )
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.cfg.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.cfg.height)
        cap.set(cv2.CAP_PROP_FPS, self.cfg.fps)
        for _ in range(self.cfg.warmup_frames):  # let exposure settle
            cap.read()
        self._cap = cap
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        log.info("camera %d opened at %dx%d", self.cfg.index, w, h)
        return self

    def read(self) -> Frame | None:
        if self._cap is None:
            raise RuntimeError("call open() first")
        ok, frame = self._cap.read()
        return frame if ok else None

    def release(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> OpenCVCamera:
        return self.open()

    def __exit__(self, *exc) -> None:
        self.release()


@contextmanager
def _quiet_stderr():
    """Hide OpenCV/AVFoundation probe messages ("out device of bound" ...) while probing."""
    try:
        fd = sys.stderr.fileno()
    except (AttributeError, OSError, ValueError):  # e.g. inside some notebooks
        yield
        return
    saved = os.dup(fd)
    with open(os.devnull, "w") as devnull:
        os.dup2(devnull.fileno(), fd)
        try:
            yield
        finally:
            os.dup2(saved, fd)
            os.close(saved)


def list_cameras(max_index: int = 5) -> list[int]:
    """Try indices 0..max_index and return the ones that deliver a frame."""
    found = []
    with _quiet_stderr():
        for i in range(max_index + 1):
            cap = cv2.VideoCapture(i, camera_backend())
            if cap.isOpened():
                ok, _ = cap.read()
                if ok:
                    found.append(i)
            cap.release()
    return found


class FolderCamera:
    """Plays back .jpg/.png files from a folder as if they were camera frames."""

    EXTS = {".jpg", ".jpeg", ".png"}

    def __init__(self, folder: str | Path, loop: bool = False):
        self.files = sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in self.EXTS)
        if not self.files:
            raise FileNotFoundError(f"no images found in {folder}")
        self.loop = loop
        self._it: Iterator[Path] = iter(self.files)

    def read(self) -> Frame | None:
        try:
            path = next(self._it)
        except StopIteration:
            if not self.loop:
                return None
            self._it = iter(self.files)
            path = next(self._it)
        return imread(path)

    def release(self) -> None:
        pass

    def __enter__(self) -> FolderCamera:
        return self

    def __exit__(self, *exc) -> None:
        self.release()
