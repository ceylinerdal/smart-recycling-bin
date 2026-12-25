"""Decide *when* to take the photo.

State machine on the cropped chamber image:

    EMPTY --(enough pixels differ from the empty-chamber background)--> MOVING
    MOVING --(N consecutive near-identical frames)--> fire once, go to WAIT_CLEAR
    WAIT_CLEAR --(chamber looks empty again)--> EMPTY
    WAIT_CLEAR --(view differs from the last capture by >= swap_min_change of the item's
                 area AND its colours differ (histogram correlation < swap_max_similarity),
                 then still, and at least swap_hold_frames after the last capture)
                 --> fire again (item swapped without the chamber emptying)

The hold after a capture is for the real bin: the backend opens a gate under the item
(firmware: open for 1.5 s), and the open lid / bin below looks like a different item.

Nothing fires while the change still touches the ROI border (an arm reaching in to drop or
take an item comes from outside the chamber): the trigger waits until the hand is gone, so
the photo shows the item alone and the item is counted once. An item so large that it lies
on the border itself is captured anyway after `edge_wait_frames`.

Change is measured per colour channel (largest of the B, G, R differences), so a coloured
item on a floor of the same brightness (red cap on a grey floor) is still seen.

`item_box` returns where the item is (pixels that differ from the empty background), so
the classifier can look at the item instead of the chamber floor around it.

So each item produces exactly one capture, taken after it has stopped moving
(no motion blur), and nothing fires while the chamber is empty.

Early decision: while MOVING, `early_ok` says the item has almost stopped (change since the
previous frame below `early_max_motion`) and does not touch the ROI border (no arm). The
pipeline may then classify and call `capture_now` before the item is fully still. The item
may still settle a little afterwards: the view it settles into becomes the new reference for
the swap check, so a settling item is not counted twice.

The empty-chamber background is learned only once the view has been still for
`stable_frames` frames (a hand or a person moving at start-up is not taken as "empty").
It is not fixed afterwards:
- while EMPTY it slowly follows the scene (running average), so light drift during the
  day does not look like an item;
- in WAIT_CLEAR, if the scene stays still for `relearn_frames` frames without becoming
  empty, the change is taken as permanent (camera moved, light switched) and the current
  view becomes the new background. Without this the trigger would wait forever.
  The previous empty background is remembered: if the view later matches it again (the
  item that stayed was taken away), the trigger goes back to it quietly instead of
  counting the bare chamber as a new item.
- if something lay in the chamber when the background was learned (start-up with an item
  inside), taking it away leaves a changed area that now looks like the floor around it
  but did not before. That is "taken away", not an item: the bare view becomes the
  background and nothing fires (live 9 Dec: empty floor had been sent as "paper 0.98").
  Colours are compared, not texture, so a plain sheet on a wrinkled floor is still an item.
- if the whole view became brighter or darker by one common factor (LED flicker, a shadow,
  the camera's auto exposure) and nothing is left once that factor is taken out, only the
  light changed: the view becomes the background and nothing fires. An item leaves a
  difference that one factor cannot explain, so it is still captured.
"""

from __future__ import annotations

import logging
from enum import StrEnum

import cv2
import numpy as np

from .config import TriggerConfig

log = logging.getLogger(__name__)


class State(StrEnum):
    EMPTY = "empty"
    MOVING = "moving"
    WAIT_CLEAR = "wait_clear"


def _colour_hist(img: np.ndarray) -> np.ndarray:
    """Hue / saturation / brightness histogram: same item turned around -> same histogram."""
    small = cv2.resize(img, (80, 80), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [18, 8, 8], [0, 180, 0, 256, 0, 256])
    return cv2.normalize(hist, hist).flatten()


def _prep(img: np.ndarray) -> np.ndarray:
    """Small colour image + blur so sensor noise does not count as change."""
    small = cv2.resize(img, (160, 120), interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(small, (5, 5), 0)


def _diff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Per-pixel change: the largest of the colour channel differences (H x W)."""
    d = cv2.absdiff(a, b)
    return d.max(axis=2) if d.ndim == 3 else d


class ItemTrigger:
    def __init__(self, cfg: TriggerConfig):
        self.cfg = cfg
        self.state = State.EMPTY
        self._background: np.ndarray | None = None
        self._background_f: np.ndarray | None = None  # float copy for the running average
        self._prev: np.ndarray | None = None
        self._stable_count = 0
        self._still_count = 0  # consecutive still frames in WAIT_CLEAR
        self._old_empty: np.ndarray | None = None  # empty background before a relearn
        self.last_change = 0.0  # share of ROI pixels that differ from the background
        self._captured: np.ndarray | None = None  # view at the last capture
        self._swap_count = 0
        self._captured_area = 0.0  # share of ROI the captured item covered
        self._captured_hist: np.ndarray | None = None
        self._edge_count = 0  # stable frames skipped because the change touches the border
        self.arm_in_view = False  # last stable frame was skipped for that reason
        self.early_ok = False  # MOVING, item almost still, not on the border: may decide early
        self._settling = False  # captured early: re-anchor once the item lies still
        self._settle_count = 0
        self._since_capture = 0  # frames since the last capture (swap hold)

    @property
    def ready(self) -> bool:
        """True once the empty background has been learned."""
        return self._background is not None

    def set_background(self, empty_chamber: np.ndarray) -> None:
        self._use_background(_prep(empty_chamber))

    def _use_background(self, prepped: np.ndarray) -> None:
        self._background = prepped
        self._background_f = prepped.astype(np.float32)
        self.state = State.EMPTY
        self._prev = None
        self._stable_count = 0
        self._still_count = 0
        self._edge_count = 0
        self.arm_in_view = False

    def _touches_edge(self, cur: np.ndarray) -> bool:
        """True if the change reaches the ROI border (an arm / hand coming in from outside)."""
        if self._background is None:
            return False
        mask = (_diff(cur, self._background) > self.cfg.diff_threshold).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        border = np.concatenate([mask[0], mask[-1], mask[1:-1, 0], mask[1:-1, -1]])
        return float(border.mean()) >= self.cfg.min_changed_ratio

    def _taken_away(self, cur: np.ndarray) -> bool:
        """True if the changed area now looks like the floor around it but did not in the
        background: something that lay there at start-up was removed (no new item)."""
        if self._background is None:
            return False
        mask = (_diff(cur, self._background) > self.cfg.diff_threshold).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        ring = cv2.dilate(mask, np.ones((15, 15), np.uint8)) - mask
        inside, around = mask.astype(bool), ring.astype(bool)
        if not inside.any() or around.sum() < inside.sum() * 0.1:
            return False  # whole view changed (camera moved): the relearn rule handles it
        floor = cur[around].mean(axis=0)
        now = float(np.abs(cur[inside].mean(axis=0) - floor).max())
        before = float(np.abs(self._background[inside].mean(axis=0) - floor).max())
        return before >= self.cfg.diff_threshold and now < self.cfg.removed_max_ratio * before

    def _only_light_changed(self, cur: np.ndarray) -> bool:
        """True if the view is the empty background times one brightness factor."""
        if self._background is None:
            return False
        bg = self._background.astype(np.float32)
        gains = np.median((cur.astype(np.float32) + 1) / (bg + 1), axis=(0, 1))
        low, high = float(gains.min()), float(gains.max())
        limit = self.cfg.light_max_gain
        if low < 1 / limit or high > limit or high - low > self.cfg.light_channel_tolerance:
            return False
        expected = np.clip(bg * gains, 0, 255).astype(np.uint8)
        return self._changed_ratio(cur, expected) < self.cfg.min_changed_ratio

    def _may_fire(self, cur: np.ndarray) -> bool:
        """Called when the view is stable enough to capture. False (wait) while an arm is in
        view, for at most `edge_wait_frames` frames."""
        if self._edge_count < self.cfg.edge_wait_frames and self._touches_edge(cur):
            self._edge_count += 1
            self.arm_in_view = True
            return False
        return True

    def capture_now(self, chamber: np.ndarray) -> None:
        """Early decision taken by the pipeline: count this item now (as if it had fired)."""
        self._capture(_prep(chamber), chamber)
        self._settling, self._settle_count = True, 0

    def _capture(self, cur: np.ndarray, chamber: np.ndarray) -> bool:
        self.state = State.WAIT_CLEAR
        self.early_ok = False
        self._settling = False
        self._captured = cur
        self._captured_hist = self._item_hist(chamber)
        self._captured_area = max(self.last_change, self.cfg.min_changed_ratio)
        self._still_count = self._swap_count = self._edge_count = 0
        self._since_capture = 0
        self.arm_in_view = False
        self._prev = cur
        return True

    def item_box(
        self, chamber: np.ndarray, margin: float = 0.15
    ) -> tuple[int, int, int, int] | None:
        """Square box (x0, y0, x1, y1) in chamber pixels around what differs from the empty
        background, grown by `margin` on each side; None if nothing stands out."""
        if self._background is None:
            return None
        diff = _diff(_prep(chamber), self._background)
        mask = (diff > self.cfg.diff_threshold).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        mask = cv2.dilate(mask, np.ones((5, 5), np.uint8))
        n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
        if n <= 1:
            return None
        blobs = stats[1:]
        big = blobs[blobs[:, cv2.CC_STAT_AREA] >= 0.25 * blobs[:, cv2.CC_STAT_AREA].max()]
        if big[:, cv2.CC_STAT_AREA].sum() < self.cfg.min_changed_ratio * mask.size:
            return None
        x0 = int(big[:, cv2.CC_STAT_LEFT].min())
        y0 = int(big[:, cv2.CC_STAT_TOP].min())
        x1 = int((big[:, cv2.CC_STAT_LEFT] + big[:, cv2.CC_STAT_WIDTH]).max())
        y1 = int((big[:, cv2.CC_STAT_TOP] + big[:, cv2.CC_STAT_HEIGHT]).max())
        h, w = chamber.shape[:2]
        sx, sy = w / mask.shape[1], h / mask.shape[0]
        cx, cy = (x0 + x1) / 2 * sx, (y0 + y1) / 2 * sy
        half = max((x1 - x0) * sx, (y1 - y0) * sy) * (0.5 + margin)
        box = (
            max(0, int(cx - half)),
            max(0, int(cy - half)),
            min(w, int(cx + half)),
            min(h, int(cy + half)),
        )
        return box if box[2] - box[0] > 8 and box[3] - box[1] > 8 else None

    def _item_hist(self, chamber: np.ndarray) -> np.ndarray:
        """Colour histogram of the item only (the chamber floor would dominate otherwise)."""
        box = self.item_box(chamber, margin=0.0)
        if box is not None:
            chamber = chamber[box[1] : box[3], box[0] : box[2]]
        return _colour_hist(chamber)

    def _changed_ratio(self, a: np.ndarray, b: np.ndarray) -> float:
        diff = _diff(a, b)
        return float(np.count_nonzero(diff > self.cfg.diff_threshold)) / diff.size

    def update(self, chamber: np.ndarray) -> bool:
        """Feed one cropped frame. Returns True exactly once per item, when it is stable."""
        cur = _prep(chamber)
        if self._background is None:
            # Start-up: wait for a still view before calling it the empty background.
            if self._prev is not None and self._changed_ratio(cur, self._prev) < (
                self.cfg.min_changed_ratio / 2
            ):
                self._stable_count += 1
            else:
                self._stable_count = 0
            self._prev = cur
            if self._stable_count >= self.cfg.stable_frames:
                self._use_background(cur)
                log.info("empty background learned")
            return False

        if (
            self._old_empty is not None
            and self._changed_ratio(cur, self._old_empty) < self.cfg.min_changed_ratio
        ):
            log.info("view matches the earlier empty background again - item was removed")
            self._use_background(self._old_empty)
            self._old_empty = None
            self._prev = cur
            return False

        self.last_change = self._changed_ratio(cur, self._background)
        present = self.last_change >= self.cfg.min_changed_ratio
        motion = 1.0 if self._prev is None else self._changed_ratio(cur, self._prev)
        still = motion < self.cfg.min_changed_ratio / 2
        self.early_ok = False

        if self.state == State.EMPTY:
            if present:
                self.state = State.MOVING
                self._stable_count = self._edge_count = 0
                self.arm_in_view = False
            elif self._background_f is not None:
                cv2.accumulateWeighted(cur, self._background_f, self.cfg.background_alpha)
                self._background = cv2.convertScaleAbs(self._background_f)

        elif self.state == State.MOVING:
            if present and motion < self.cfg.early_max_motion:
                self.early_ok = not (
                    self._touches_edge(cur)
                    or self._taken_away(cur)
                    or self._only_light_changed(cur)
                )
            if not present:
                self.state = State.EMPTY  # something passed through without stopping
            elif still:
                self._stable_count += 1
                if self._stable_count >= self.cfg.stable_frames and self._only_light_changed(cur):
                    log.info("only the light changed - floor relearned")
                    self._use_background(cur)
                    self._old_empty = None
                    self._prev = cur
                    return False
                if self._stable_count >= self.cfg.stable_frames and self._may_fire(cur):
                    if self._taken_away(cur):
                        log.info("something that lay there was taken away - floor relearned")
                        self._use_background(cur)
                        self._old_empty = None
                        self._prev = cur
                        return False
                    return self._capture(cur, chamber)
            else:
                self._stable_count = 0
                self.arm_in_view = False

        elif self.state == State.WAIT_CLEAR:
            self._since_capture += 1
            if not present:
                self.state = State.EMPTY
                self._old_empty = None  # the current background is confirmed empty
            elif self._settling:
                # Decided early: wait until the item lies still, then use that view as the
                # reference for the swap check (no second message for the same item).
                self._settle_count = self._settle_count + 1 if still else 0
                if self._settle_count >= self.cfg.stable_frames:
                    self._captured = cur
                    self._captured_hist = self._item_hist(chamber)
                    self._captured_area = max(self.last_change, self.cfg.min_changed_ratio)
                    self._settling = False
            else:
                swapped = (
                    self._since_capture >= self.cfg.swap_hold_frames
                    and self._captured is not None
                    and self._changed_ratio(cur, self._captured)
                    >= self.cfg.swap_min_change * self._captured_area
                    and self._captured_hist is not None
                    and cv2.compareHist(
                        self._item_hist(chamber), self._captured_hist, cv2.HISTCMP_CORREL
                    )
                    < self.cfg.swap_max_similarity
                )
                self._swap_count = self._swap_count + 1 if swapped and still else 0
                if self._swap_count >= self.cfg.stable_frames and self._may_fire(cur):
                    log.info("a different item replaced the last one - capturing it")
                    return self._capture(cur, chamber)
                self._still_count = self._still_count + 1 if still else 0
                if self._still_count >= self.cfg.relearn_frames:
                    log.info(
                        "scene unchanged for %d frames - taking it as the new empty background",
                        self._still_count,
                    )
                    if self._old_empty is None:
                        self._old_empty = self._background
                    self._use_background(cur)
                    self._prev = cur
                    return False

        self._prev = cur
        return False
