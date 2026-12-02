"""Camera sources.

Every source follows the same small interface (`FrameSource`), so the rest of the code
does not care whether frames come from the real USB webcam or from a folder of photos.
`FolderCamera` lets you develop and test the whole pipeline without the bin hardware.
"""

from __future__ import annotations

import logging
import os
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from .config import CameraConfig
from .io_utils import imread
from .platform import auto_exposure_value, camera_backend, camera_permission_hint

log = logging.getLogger(__name__)

Frame = np.ndarray  # BGR image, shape (H, W, 3), dtype uint8


class FrameSource(Protocol):
    def read(self) -> Frame | None: ...
    def release(self) -> None: ...


class OpenCVCamera:
    """Real webcam via OpenCV. Use as a context manager so the camera is always released.

    A lost frame (loose USB cable, camera taken by another program) does not end the run
    at once: the camera is reopened up to `reconnect_tries` times, `reconnect_delay_s`
    apart. Only then does `read()` return None, which stops the pipeline.
    """

    def __init__(self, cfg: CameraConfig):
        self.cfg = cfg
        self._cap: cv2.VideoCapture | None = None
        self.controls: dict[str, bool] = {}  # camera control -> accepted by the camera?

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
        self.controls = self._apply_controls(cap)
        for _ in range(self.cfg.warmup_frames):  # let exposure settle
            cap.read()
        self._cap = cap
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        log.info("camera %d opened at %dx%d", self.cfg.index, w, h)
        return self

    def _apply_controls(self, cap: cv2.VideoCapture) -> dict[str, bool]:
        """Set the camera controls given in the config (auto switches first, then the fixed
        values). Returns which ones the camera accepted; others are logged once."""
        c = self.cfg
        wanted: list[tuple[str, int, float]] = []
        if c.auto_exposure is not None:
            wanted.append(
                ("auto_exposure", cv2.CAP_PROP_AUTO_EXPOSURE, auto_exposure_value(c.auto_exposure))
            )
        if c.auto_white_balance is not None:
            wanted.append(("auto_white_balance", cv2.CAP_PROP_AUTO_WB, float(c.auto_white_balance)))
        if c.autofocus is not None:
            wanted.append(("autofocus", cv2.CAP_PROP_AUTOFOCUS, float(c.autofocus)))
        if c.exposure is not None:
            wanted.append(("exposure", cv2.CAP_PROP_EXPOSURE, float(c.exposure)))
        if c.white_balance is not None:
            wanted.append(("white_balance", cv2.CAP_PROP_WB_TEMPERATURE, float(c.white_balance)))
        if c.focus is not None:
            wanted.append(("focus", cv2.CAP_PROP_FOCUS, float(c.focus)))
        accepted = {}
        for name, prop, value in wanted:
            accepted[name] = bool(cap.set(prop, value))
            if accepted[name]:
                log.info("camera %d: %s = %s", c.index, name, value)
            else:
                log.warning(
                    "camera %d: %s not supported by this camera / backend - left on auto",
                    c.index,
                    name,
                )
        return accepted

    def read(self) -> Frame | None:
        if self._cap is None:
            raise RuntimeError("call open() first")
        ok, frame = self._cap.read()
        if ok:
            return frame
        for attempt in range(1, self.cfg.reconnect_tries + 1):
            log.warning(
                "camera %d: no frame - reconnecting (%d/%d)",
                self.cfg.index,
                attempt,
                self.cfg.reconnect_tries,
            )
            self.release()
            time.sleep(self.cfg.reconnect_delay_s)
            try:
                self.open()
            except RuntimeError:
                continue
            assert self._cap is not None
            ok, frame = self._cap.read()
            if ok:
                log.info("camera %d is back", self.cfg.index)
                return frame
        log.error("camera %d lost - check the USB cable", self.cfg.index)
        return None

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


def describe_cameras(max_index: int = 5) -> list[tuple[int, int, int]]:
    """(index, width, height) of every index 0..max_index that delivers a frame, at the
    camera's default size - tells the built-in camera and a USB webcam apart."""
    found = []
    with _quiet_stderr():
        for i in range(max_index + 1):
            cap = cv2.VideoCapture(i, camera_backend())
            if cap.isOpened():
                ok, frame = cap.read()
                if ok and frame is not None:
                    found.append((i, int(frame.shape[1]), int(frame.shape[0])))
            cap.release()
    return found


def list_cameras(max_index: int = 5) -> list[int]:
    """Indices 0..max_index that deliver a frame."""
    return [i for i, _, _ in describe_cameras(max_index)]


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
