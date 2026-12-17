"""Find the ROI by itself: the plain chamber floor in a view of the EMPTY bin.

Used once at set-up (`smartbin roi --auto`), not while sorting: a ROI that moved during the
run would make the trigger relearn the floor, and an item could be taken for the floor edge.

    empty bin, several frames -> median (sensor noise and a passing shadow disappear)
      -> floor colour = median of a patch in the centre of the frame (the camera looks at
         the middle of the floor)
      -> mask: pixels whose colour is close to it (brightness may drift more than colour:
         light falls off towards the walls)
      -> the connected part of the mask that contains the centre
      -> the largest rectangle that lies (almost) completely inside it, minus a margin
         (walls, the edge of the floor and the slot the items fall through stay out)

The result is fractions of the frame (x, y, width, height), like `roi` in the YAML. It is
refused (None + reason) if the centre is not floor-like, the floor is too small or the view
is too dark - then set the ROI by hand (`smartbin roi X Y W H` or `smartbin preview`).
"""

from __future__ import annotations

import cv2
import numpy as np

from .config import RoiAutoConfig

WORK_WIDTH = 320  # the search runs on a small copy: fast, and fine detail does not matter


def median_view(frames: list[np.ndarray]) -> np.ndarray:
    """Pixel-wise median of a few frames of the empty bin."""
    if not frames:
        raise ValueError("no frames")
    return np.median(np.stack(frames), axis=0).astype(np.uint8)


def floor_mask(view: np.ndarray, cfg: RoiAutoConfig) -> np.ndarray | None:
    """Boolean mask (small size) of the floor region that contains the centre, or None."""
    h, w = view.shape[:2]
    small = cv2.resize(view, (WORK_WIDTH, max(1, round(h * WORK_WIDTH / w))))
    small = cv2.GaussianBlur(small, (5, 5), 0)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.int16)
    sh, sw = lab.shape[:2]
    ph, pw = max(1, round(sh * cfg.seed_size / 2)), max(1, round(sw * cfg.seed_size / 2))
    seed = np.median(
        lab[sh // 2 - ph : sh // 2 + ph, sw // 2 - pw : sw // 2 + pw].reshape(-1, 3), 0
    )
    d = np.abs(lab - seed)
    close = (d[..., 0] <= cfg.brightness_tolerance) & (
        d[..., 1:].max(axis=2) <= cfg.color_tolerance
    )
    mask = cv2.morphologyEx(close.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    _, labels = cv2.connectedComponents(mask)
    centre = labels[sh // 2, sw // 2]
    if centre == 0:
        return None
    return labels == centre


def _inner_rect(mask: np.ndarray, min_fill: float) -> tuple[int, int, int, int] | None:
    """Largest-ish axis-aligned rectangle (x0, y0, x1, y1, end exclusive) inside `mask`:
    start from the bounding box and keep dropping the border line with the most non-floor
    pixels until every border line is at least `min_fill` floor."""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
    while x1 - x0 > 2 and y1 - y0 > 2:
        sides = {
            "top": mask[y0, x0:x1].mean(),
            "bottom": mask[y1 - 1, x0:x1].mean(),
            "left": mask[y0:y1, x0].mean(),
            "right": mask[y0:y1, x1 - 1].mean(),
        }
        worst = min(sides, key=lambda k: sides[k])
        if sides[worst] >= min_fill:
            return x0, y0, x1, y1
        if worst == "top":
            y0 += 1
        elif worst == "bottom":
            y1 -= 1
        elif worst == "left":
            x0 += 1
        else:
            x1 -= 1
    return None


def find_floor_roi(
    view: np.ndarray, cfg: RoiAutoConfig
) -> tuple[tuple[float, float, float, float] | None, str]:
    """ROI (x, y, w, h fractions) of the empty floor in `view`, or (None, reason)."""
    if float(view.mean()) < cfg.min_brightness:
        return None, "the view is too dark - switch the LED on"
    mask = floor_mask(view, cfg)
    if mask is None:
        return None, "the centre of the view is not plain floor - point the camera at the floor"
    rect = _inner_rect(mask, cfg.min_fill)
    if rect is None:
        return None, "no plain rectangle found on the floor"
    sh, sw = mask.shape
    x0, y0, x1, y1 = rect
    mx, my = cfg.margin * (x1 - x0), cfg.margin * (y1 - y0)
    x, y = (x0 + mx) / sw, (y0 + my) / sh
    w, h = (x1 - x0 - 2 * mx) / sw, (y1 - y0 - 2 * my) / sh
    if w * h < cfg.min_area:
        return None, (
            f"the plain floor covers only {w * h:.0%} of the view (needs {cfg.min_area:.0%}) - "
            "is the floor plain and the bin empty?"
        )
    roi = (round(x, 3), round(y, 3), round(w, 3), round(h, 3))
    return roi, f"floor found: {w * h:.0%} of the view"
