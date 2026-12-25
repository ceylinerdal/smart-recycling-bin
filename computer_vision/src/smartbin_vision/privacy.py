"""Privacy by design (KVKK, Law 6698).

Two rules run on every frame, before anything else sees it:
1. crop_roi:   keep only the input chamber; the rest of the frame is thrown away.
2. FaceGuard:  faces are searched in the full frame. With scope "roi" (default) the frame
               is dropped only if a face (box grown by `margin`) reaches into the ROI, so a
               person standing next to the bin does not stop sorting while the crop that is
               classified and stored never contains a face. Scope "frame" drops the frame
               for a face anywhere.
The aim is that the subsystem never processes personal data at all.
"""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np

from .config import Config

Box = tuple[float, float, float, float]  # x, y, w, h in pixels

log = logging.getLogger(__name__)


def crop_roi(frame: np.ndarray, roi: tuple[float, float, float, float]) -> np.ndarray:
    """Crop the region of interest given as fractions (x, y, w, h) of the frame."""
    h, w = frame.shape[:2]
    x0, y0 = int(roi[0] * w), int(roi[1] * h)
    x1, y1 = int((roi[0] + roi[2]) * w), int((roi[1] + roi[3]) * h)
    x1, y1 = min(x1, w), min(y1, h)
    if x1 <= x0 or y1 <= y0:
        raise ValueError(f"ROI {roi} gives an empty crop for frame {w}x{h}")
    return frame[y0:y1, x0:x1].copy()


def roi_from_points(
    p0: tuple[int, int], p1: tuple[int, int], width: int, height: int, min_size: float = 0.05
) -> tuple[float, float, float, float] | None:
    """ROI fractions (x, y, w, h) from two corners dragged with the mouse, in any order.
    Points outside the frame are clamped. Returns None if the box is smaller than
    `min_size` of the frame on either side (a click, not a drag)."""
    xs = sorted(min(max(v, 0), width) for v in (p0[0], p1[0]))
    ys = sorted(min(max(v, 0), height) for v in (p0[1], p1[1]))
    x, y = xs[0] / width, ys[0] / height
    w, h = (xs[1] - xs[0]) / width, (ys[1] - ys[0]) / height
    if w < min_size or h < min_size:
        return None
    return (round(x, 3), round(y, 3), round(w, 3), round(h, 3))


# Keyboard ROI editing in `preview` (for when a mouse drag does not reach the window):
# i/k/j/l move up/down/left/right, + / - grow / shrink around the centre.
ROI_KEYS: dict[str, tuple[float, float, float]] = {
    "i": (0.0, -1.0, 0.0),
    "k": (0.0, 1.0, 0.0),
    "j": (-1.0, 0.0, 0.0),
    "l": (1.0, 0.0, 0.0),
    "+": (0.0, 0.0, 1.0),
    "=": (0.0, 0.0, 1.0),
    "-": (0.0, 0.0, -1.0),
}


# Arrow-key codes from cv2.waitKeyEx (macOS, Windows, Linux) -> the move letters above.
ARROW_KEYS: dict[int, str] = {
    63232: "i", 63233: "k", 63234: "j", 63235: "l",  # macOS
    2490368: "i", 2621440: "k", 2424832: "j", 2555904: "l",  # Windows
    65362: "i", 65364: "k", 65361: "j", 65363: "l",  # Linux (GTK)
}  # fmt: skip


def key_name(code: int) -> str:
    """One lower-case character for a cv2.waitKeyEx code ("" for no key), so Caps Lock and
    the arrow keys work too."""
    if code < 0:
        return ""
    if code in ARROW_KEYS:
        return ARROW_KEYS[code]
    low = code & 0xFF
    return chr(low).lower() if 32 < low < 127 else ""


def check_roi(roi: tuple[float, ...], min_size: float = 0.05) -> tuple[float, float, float, float]:
    """A typed-in ROI (x, y, w, h fractions): inside the frame and not tiny, else ValueError."""
    if len(roi) != 4:
        raise ValueError("give 4 numbers: x y width height (fractions 0-1)")
    x, y, w, h = roi
    if min(x, y) < 0 or w < min_size or h < min_size or x + w > 1.0001 or y + h > 1.0001:
        raise ValueError(
            f"roi {list(roi)} must lie inside the frame (x + width <= 1, y + height <= 1) "
            f"and each side >= {min_size}"
        )
    return (round(x, 3), round(y, 3), round(w, 3), round(h, 3))


def nudge_roi(
    roi: tuple[float, float, float, float], key: str, step: float = 0.02, min_size: float = 0.05
) -> tuple[float, float, float, float]:
    """Move or resize the ROI by one keyboard step; it always stays inside the frame and at
    least `min_size` on each side. Unknown keys return the ROI unchanged."""
    if key not in ROI_KEYS:
        return roi
    dx, dy, grow = ROI_KEYS[key]
    x, y, w, h = roi
    if grow:
        nw = min(max(w + 2 * step * grow, min_size), 1.0)
        nh = min(max(h + 2 * step * grow, min_size), 1.0)
        x, y, w, h = x - (nw - w) / 2, y - (nh - h) / 2, nw, nh
    x = min(max(x + dx * step, 0.0), 1.0 - w)
    y = min(max(y + dy * step, 0.0), 1.0 - h)
    return (round(x, 3), round(y, 3), round(w, 3), round(h, 3))


ASSETS = Path(__file__).with_name("assets")
YUNET_MODEL = ASSETS / "face_detection_yunet_2023mar.onnx"


def _load_yunet(path: Path, input_size: tuple[int, int], score_threshold: float):
    """YuNet from memory: on Windows OpenCV cannot open a path with non-ASCII characters
    (e.g. a Turkish user name), so Python reads the file."""
    model = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    config = np.empty(0, dtype=np.uint8)  # ONNX needs no separate config
    return cv2.FaceDetectorYN.create("onnx", model, config, input_size, score_threshold)


def _load_haar(path: Path) -> cv2.CascadeClassifier:
    """Haar cascade from memory, for the same reason. Empty classifier if it cannot be read."""
    cascade = cv2.CascadeClassifier()
    if path.exists():
        xml = path.read_text(encoding="utf-8")
        storage = cv2.FileStorage(xml, cv2.FILE_STORAGE_READ | cv2.FILE_STORAGE_MEMORY)
        cascade.read(storage.getFirstTopLevelNode())
        storage.release()
    return cascade


def _grow(box: Box, margin: float) -> Box:
    x, y, w, h = box
    return x - w * margin, y - h * margin, w * (1 + 2 * margin), h * (1 + 2 * margin)


def _overlaps(a: Box, b: Box) -> bool:
    return a[0] < b[0] + b[2] and b[0] < a[0] + a[2] and a[1] < b[1] + b[3] and b[1] < a[1] + a[3]


class FaceGuard:
    """Detects faces in the full frame; runs offline.

    Two detectors:
    - "yunet" (default): small CNN bundled in assets/ (MIT). On TrashNet it raised a false
      alarm on 0.8 % of paper images and found 99 % of faces (threshold 0.8).
    - "haar": OpenCV's 2001 Haar cascade. Same test: 10.9 % false alarms on paper and only
      90 % of faces found, so it is kept only as a fallback.
    """

    def __init__(
        self,
        enabled: bool = True,
        grace_frames: int = 15,
        detector: str = "yunet",
        score_threshold: float = 0.8,
        detect_width: int = 640,
        scope: str = "roi",
        roi: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0),
        margin: float = 0.25,
    ):
        if scope not in ("roi", "frame"):
            raise ValueError(f"unknown face scope '{scope}' (use 'roi' or 'frame')")
        self.enabled = enabled
        self.detector = detector
        self.detect_width = detect_width
        self.scope = scope
        self.roi = roi
        self.margin = margin
        self.last_faces: list[Box] = []  # boxes from the last frame, for the preview
        self._haar = None
        self._yunet = None
        # Detectors miss a face in some frames. After a face is seen, keep dropping frames
        # until `grace_frames` frames in a row are face-free (safer, and no log flicker).
        self.grace_frames = grace_frames
        self._since_face = grace_frames + 1
        self._face_visible = False
        self.dropped_frames = 0
        if not enabled:
            return
        if detector == "yunet":
            if not YUNET_MODEL.exists():
                raise RuntimeError(f"face model missing: {YUNET_MODEL}")
            self._yunet = _load_yunet(YUNET_MODEL, (detect_width, detect_width), score_threshold)
        elif detector == "haar":
            folder = Path(cv2.data.haarcascades)  # pyright: ignore[reportAttributeAccessIssue]
            path = folder / "haarcascade_frontalface_default.xml"
            self._haar = _load_haar(path)
            if self._haar.empty():
                raise RuntimeError(
                    f"could not load face cascade from {path}. "
                    "OpenCV 5 no longer ships it: install 'opencv-python>=4.9,<5'."
                )
        else:
            raise ValueError(f"unknown face detector '{detector}' (use 'yunet' or 'haar')")

    @classmethod
    def from_config(cls, cfg: Config) -> FaceGuard:
        p = cfg.privacy
        return cls(
            enabled=p.face_guard,
            detector=p.face_detector,
            score_threshold=p.face_score_threshold,
            scope=p.face_scope,
            roi=cfg.roi,
            margin=p.face_margin,
        )

    def _detect(self, frame: np.ndarray) -> list[Box]:
        """Face boxes in full-frame pixel coordinates."""
        if self._yunet is not None:
            h, w = frame.shape[:2]
            scale = min(1.0, self.detect_width / w)
            small = cv2.resize(frame, (int(w * scale), int(h * scale))) if scale < 1 else frame
            self._yunet.setInputSize((small.shape[1], small.shape[0]))
            _, faces = self._yunet.detect(small)
            if faces is None:
                return []
            return [(f[0] / scale, f[1] / scale, f[2] / scale, f[3] / scale) for f in faces]
        if self._haar is not None:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            found = self._haar.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
            )
            return [tuple(float(v) for v in b) for b in found]  # type: ignore[misc]
        return []

    def _blocking(self, frame: np.ndarray, faces: list[Box]) -> bool:
        if not faces:
            return False
        if self.scope == "frame":
            return True
        h, w = frame.shape[:2]
        rx, ry, rw, rh = self.roi
        roi_px = (rx * w, ry * h, rw * w, rh * h)
        return any(_overlaps(_grow(f, self.margin), roi_px) for f in faces)

    def contains_face(self, frame: np.ndarray) -> bool:
        """True if this frame must be dropped (a face reaches the ROI, or grace window)."""
        if not self.enabled:
            return False
        self.last_faces = self._detect(frame)
        blocking = self._blocking(frame, self.last_faces)
        self._since_face = 0 if blocking else self._since_face + 1
        found = self._since_face <= self.grace_frames
        if found:
            self.dropped_frames += 1
        if found and not self._face_visible:
            log.warning("face in the ROI - frames are dropped until it leaves (KVKK guard)")
        elif not found and self._face_visible:
            log.info("face left the ROI - %d frame(s) were dropped", self.dropped_frames)
            self.dropped_frames = 0
        self._face_visible = found
        return found
