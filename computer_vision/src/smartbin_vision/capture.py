"""Dataset collection: live preview, one key per class, saves the cropped chamber.

Saving the ROI crop (not the full frame) means training images look exactly like the
images the model will see at run time, and nothing outside the chamber is ever stored.
Frames with a detected face are refused.

Keys: first letter of each class (p/l/m/o by default), n = next item,
b = learn the empty floor, q = quit.

With `model.crop_to_item` (default) the saved photo is the same crop the live pipeline
classifies: the box around what differs from the empty floor (`ItemTrigger.item_box`,
same `model.item_margin`). So start with the box EMPTY and press `b`; press it again when
the light changes. A photo is refused while no item stands out from the floor.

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
import numpy as np

from .camera import OpenCVCamera
from .classifier import Classifier, live_label
from .config import Config
from .io_utils import imwrite
from .privacy import FaceGuard, crop_roi
from .trigger import ItemTrigger

log = logging.getLogger(__name__)

DEFAULT_KEYS = {"paper": "p", "plastic": "l", "metal": "m", "other": "o"}
NEXT_ITEM_KEY = "n"
BACKGROUND_KEY = "b"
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


def photo_to_save(
    chamber: np.ndarray, trigger: ItemTrigger, crop_to_item: bool, margin: float
) -> tuple[np.ndarray | None, str]:
    """The image to store for one key press, or None and the reason.

    Mirrors the live pipeline: with `crop_to_item` the model sees only the item, so the
    training photo is that same crop."""
    if not crop_to_item:
        return chamber, ""
    if not trigger.ready:
        return None, "empty floor not learned - empty the box, press b"
    box = trigger.item_box(chamber, margin)
    if box is None:
        return None, "no item found on the floor - not saved"
    x0, y0, x1, y1 = box
    return chamber[y0:y1, x0:x1].copy(), ""


def run_capture(cfg: Config, out_dir: Path, classifier: Classifier | None = None) -> dict[str, int]:
    """Collect photos. With a classifier, the model's label for the item crop is shown
    live above the yellow box (nothing extra is stored)."""
    keys = {ord(DEFAULT_KEYS.get(c, c[0])): c for c in cfg.classes}
    for c in cfg.classes:
        (out_dir / c).mkdir(parents=True, exist_ok=True)
    counts = {c: len(list((out_dir / c).glob("*.jpg"))) for c in cfg.classes}
    guard = FaceGuard.from_config(cfg)
    help_text = "  ".join(f"{chr(k)}={c}" for k, c in keys.items()) + "  n=next item  q=quit"
    item, item_photos = next_item_number(out_dir), 0
    log.info("starting at item %d", item)
    crop_to_item, margin = cfg.model.crop_to_item, cfg.model.item_margin
    trigger = ItemTrigger(cfg.trigger)
    notice, notice_until = "", 0.0
    if crop_to_item:
        log.info("empty the box and press b to learn the floor")

    with OpenCVCamera(cfg.camera) as cam:
        while True:
            frame = cam.read()
            if frame is None:
                log.error("frame could not be read")
                break
            face = guard.contains_face(frame)
            chamber = crop_roi(frame, cfg.roi)
            view = frame.copy()
            h, w = view.shape[:2]
            x, y, rw, rh = cfg.roi
            rx, ry = int(x * w), int(y * h)
            cv2.rectangle(
                view,
                (rx, ry),
                (int((x + rw) * w), int((y + rh) * h)),
                (0, 0, 255) if face else (0, 255, 0),
                2,
            )
            if crop_to_item and trigger.ready and not face:
                box = trigger.item_box(chamber, margin)
                if box is not None:  # what will be saved
                    bx0, by0, bx1, by1 = box
                    cv2.rectangle(
                        view, (rx + bx0, ry + by0), (rx + bx1, ry + by1), (0, 220, 255), 2
                    )
                    if classifier is not None:
                        text, sure = live_label(
                            classifier.predict(chamber[by0:by1, bx0:bx1]),
                            cfg.model.confidence_threshold,
                            cfg.model.class_thresholds,
                        )
                        cv2.putText(
                            view,
                            text,
                            (rx + bx0, max(20, ry + by0 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            (0, 255, 0) if sure else (0, 220, 255),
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
            if time.time() < notice_until:
                status, colour = notice, (0, 220, 255)
            elif crop_to_item and not trigger.ready:
                status, colour = "EMPTY FLOOR NOT LEARNED - empty the box, press b", (0, 220, 255)
            else:
                status, colour = "b = learn empty floor again (box empty)", (200, 200, 200)
            cv2.putText(view, status, (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2)
            cv2.imshow("smartbin capture", view)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord(NEXT_ITEM_KEY):
                if item_photos:
                    item, item_photos = item + 1, 0
                log.info("next item: %d", item)
            if key == ord(BACKGROUND_KEY) and not face:
                trigger.set_background(chamber)
                notice, notice_until = "empty floor learned", time.time() + 2
                log.info("empty floor learned")
            if key in keys and not face:
                cls = keys[key]
                image, reason = photo_to_save(chamber, trigger, crop_to_item, margin)
                if image is None:
                    notice, notice_until = reason, time.time() + 2
                    log.warning(reason)
                    continue
                name = photo_name(cls, item, time.time())
                imwrite(out_dir / cls / name, image)
                item_photos += 1
                counts[cls] += 1
                log.info("saved %s/%s", cls, name)
    cv2.destroyAllWindows()
    return counts
