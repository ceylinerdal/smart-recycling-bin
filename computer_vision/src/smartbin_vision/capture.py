"""Dataset collection: live preview, one key per class, saves the cropped chamber.

Saving the ROI crop (not the full frame) means training images look exactly like the
images the model will see at run time, and nothing outside the chamber is ever stored.
Frames with a detected face are refused.

Keys: first letter of each class (p/l/m/o by default), n = next item, q = quit.

Every photo carries an item number (`paper_i007_<time>.jpg`). Press `n` before putting a
new physical item in the chamber; all photos of one item then stay together in the same
split (train / val / test), so the test set never contains an item seen in training.
"""

from __future__ import annotations

import logging
import re
import time
from pathlib import Path

import cv2

from .camera import OpenCVCamera
from .config import Config
from .io_utils import imwrite
from .privacy import FaceGuard, crop_roi

log = logging.getLogger(__name__)

DEFAULT_KEYS = {"paper": "p", "plastic": "l", "metal": "m", "other": "o"}
NEXT_ITEM_KEY = "n"
ITEM_RE = re.compile(r"_i(\d+)_")


def item_of(name: str) -> int | None:
    """Item number from a capture file name, or None (e.g. public dataset files)."""
    m = ITEM_RE.search(name)
    return int(m.group(1)) if m else None


def next_item_number(out_dir: Path) -> int:
    """One more than the highest item number already saved, so sessions never reuse one."""
    found = [item_of(p.name) for p in out_dir.rglob("*.jpg")]
    return max((i for i in found if i is not None), default=0) + 1


def photo_name(cls: str, item: int, now: float) -> str:
    stamp = time.strftime("%Y%m%d_%H%M%S", time.localtime(now))
    return f"{cls}_i{item:03d}_{stamp}_{int(now * 1000) % 1000:03d}.jpg"


def run_capture(cfg: Config, out_dir: Path) -> dict[str, int]:
    keys = {ord(DEFAULT_KEYS.get(c, c[0])): c for c in cfg.classes}
    for c in cfg.classes:
        (out_dir / c).mkdir(parents=True, exist_ok=True)
    counts = {c: len(list((out_dir / c).glob("*.jpg"))) for c in cfg.classes}
    guard = FaceGuard.from_config(cfg)
    help_text = "  ".join(f"{chr(k)}={c}" for k, c in keys.items()) + "  n=next item  q=quit"
    item, item_photos = next_item_number(out_dir), 0
    log.info("starting at item %d", item)

    with OpenCVCamera(cfg.camera) as cam:
        while True:
            frame = cam.read()
            if frame is None:
                log.error("frame could not be read")
                break
            face = guard.contains_face(frame)
            view = frame.copy()
            h, w = view.shape[:2]
            x, y, rw, rh = cfg.roi
            cv2.rectangle(
                view,
                (int(x * w), int(y * h)),
                (int((x + rw) * w), int((y + rh) * h)),
                (0, 0, 255) if face else (0, 255, 0),
                2,
            )
            cv2.putText(
                view,
                "  ".join(f"{c}:{n}" for c, n in counts.items())
                + f"   item {item}: {item_photos} photo(s)",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )
            cv2.putText(
                view,
                "FACE - saving disabled" if face else help_text,
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255) if face else (255, 255, 255),
                2,
            )
            cv2.imshow("smartbin capture", view)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord(NEXT_ITEM_KEY):
                if item_photos:
                    item, item_photos = item + 1, 0
                log.info("next item: %d", item)
            if key in keys and not face:
                cls = keys[key]
                name = photo_name(cls, item, time.time())
                imwrite(out_dir / cls / name, crop_roi(frame, cfg.roi))
                item_photos += 1
                counts[cls] += 1
                log.info("saved %s/%s", cls, name)
    cv2.destroyAllWindows()
    return counts
