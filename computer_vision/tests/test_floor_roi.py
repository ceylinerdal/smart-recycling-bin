"""floor_roi.py: find the plain floor of the empty bin (smartbin roi --auto)."""

import cv2
import numpy as np

from smartbin_vision.config import RoiAutoConfig
from smartbin_vision.floor_roi import find_floor_roi, median_view

CFG = RoiAutoConfig()
W, H = 640, 480
FLOOR = (40, 120, 500, 330)  # x0, y0, x1, y1 of the floor in the synthetic view


def bin_view(floor_bgr=(215, 220, 222), falloff=35, seed=0) -> np.ndarray:
    """Top-down view of an empty bin: dark walls, a light floor that gets darker towards
    the walls (LED in the middle), a bit of sensor noise."""
    rng = np.random.default_rng(seed)
    img = np.full((H, W, 3), (60, 55, 50), np.int16)
    x0, y0, x1, y1 = FLOOR
    yy, xx = np.mgrid[y0:y1, x0:x1]
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    r = np.hypot((xx - cx) / ((x1 - x0) / 2), (yy - cy) / ((y1 - y0) / 2)) / np.sqrt(2)
    img[y0:y1, x0:x1] = np.array(floor_bgr, np.int16) - (falloff * r)[..., None]
    img += rng.integers(-3, 4, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def to_px(roi):
    x, y, w, h = roi
    return x * W, y * H, (x + w) * W, (y + h) * H


def test_finds_the_floor_with_a_margin_and_without_walls():
    roi, reason = find_floor_roi(bin_view(), CFG)
    assert roi is not None, reason
    x0, y0, x1, y1 = to_px(roi)
    fx0, fy0, fx1, fy1 = FLOOR
    assert fx0 < x0 and fy0 < y0 and x1 < fx1 and y1 < fy1  # inside the floor (walls out)
    assert (x1 - x0) * (y1 - y0) > 0.7 * (fx1 - fx0) * (fy1 - fy0)  # but most of it


def test_floor_off_centre_in_the_frame_is_still_found():
    view = np.roll(bin_view(), 60, axis=1)  # camera a little to the side
    roi, reason = find_floor_roi(view, CFG)
    assert roi is not None, reason
    x0, _, x1, _ = to_px(roi)
    assert x0 > FLOOR[0] + 60 and x1 < FLOOR[2] + 60


def test_an_item_in_the_middle_is_refused():
    view = bin_view()
    cv2.circle(view, (W // 2, H // 2), 70, (30, 40, 200), -1)  # a red can lying in the bin
    roi, reason = find_floor_roi(view, CFG)
    assert roi is None
    assert "floor" in reason


def test_dark_view_is_refused():
    roi, reason = find_floor_roi(np.full((H, W, 3), 8, np.uint8), CFG)
    assert roi is None and "dark" in reason


def test_patterned_floor_is_refused():
    view = bin_view()
    tile = (np.indices((H, W)).sum(axis=0) // 24) % 2 == 0  # checkerboard: no plain floor
    view[tile] = (30, 30, 30)
    roi, _ = find_floor_roi(view, CFG)
    assert roi is None


def test_median_removes_a_passing_shadow():
    frames = [bin_view(seed=i) for i in range(5)]
    frames[2][:, : W // 2] //= 3  # one frame with a hand's shadow over half the view
    roi, reason = find_floor_roi(median_view(frames), CFG)
    assert roi is not None, reason
    assert to_px(roi)[0] < W / 4  # the left half of the floor is still in the ROI


def test_cli_auto_on_a_photo_dry_run(tmp_path, capsys):
    from smartbin_vision.cli import main

    path = tmp_path / "empty_bin.png"
    cv2.imwrite(str(path), bin_view())
    assert main(["roi", "--auto", "--image", str(path), "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "floor found" in out and "not saved" in out


def overlaps(roi, box) -> bool:
    x0, y0, x1, y1 = to_px(roi)
    bx0, by0, bx1, by1 = box
    return x0 < bx1 and bx0 < x1 and y0 < by1 and by0 < y1


def test_dark_gate_slot_in_a_floor_corner_stays_out():
    view = bin_view()
    slot = (380, 120, 500, 200)  # the gate opening in the top-right corner of the floor
    view[slot[1] : slot[3], slot[0] : slot[2]] = (20, 20, 20)
    roi, reason = find_floor_roi(view, CFG)
    assert roi is not None, reason
    assert not overlaps(roi, slot)


def test_floor_coloured_label_on_the_wall_is_not_floor():
    view = bin_view()
    label = (540, 20, 630, 100)  # a light sticker on the wall, not connected to the floor
    view[label[1] : label[3], label[0] : label[2]] = (215, 220, 222)
    roi, reason = find_floor_roi(view, CFG)
    assert roi is not None, reason
    assert not overlaps(roi, label)
    assert to_px(roi)[2] < FLOOR[2]


def test_light_wall_strip_beside_the_floor_is_not_joined_to_it():
    view = bin_view()
    strip = (560, 0, 630, H)  # a light wall along the whole right side, dark gap before it
    view[:, strip[0] : strip[2]] = (215, 220, 222)
    roi, reason = find_floor_roi(view, CFG)
    assert roi is not None, reason
    assert to_px(roi)[2] < FLOOR[2]  # ends on the floor, not across the dark gap
