"""Item trigger: when to take the photo, item box, background learning, swap rule."""

from dataclasses import replace

import numpy as np

from smartbin_vision.trigger import ItemTrigger, State


def test_trigger_fires_once_per_item(trigger_cfg, helpers):
    t = ItemTrigger(trigger_cfg)
    t.set_background(helpers.empty())
    fired = [t.update(f) for f in [helpers.empty()] * 3 + [helpers.item()] * 8]
    assert sum(fired) == 1
    assert t.state == State.WAIT_CLEAR
    for _ in range(2):
        t.update(helpers.empty())
    assert t.state == State.EMPTY


def test_trigger_ignores_empty_chamber(trigger_cfg, helpers):
    t = ItemTrigger(trigger_cfg)
    t.set_background(helpers.empty())
    noisy = [
        np.clip(
            helpers.empty().astype(int) + np.random.randint(-5, 5, (480, 640, 3)), 0, 255
        ).astype(np.uint8)
        for _ in range(10)
    ]
    assert not any(t.update(f) for f in noisy)


def test_trigger_waits_while_item_moves(trigger_cfg, helpers):
    t = ItemTrigger(trigger_cfg)
    t.set_background(helpers.empty())
    moving = [helpers.item(x=100 + 40 * i) for i in range(8)]
    assert not any(t.update(f) for f in moving)


def test_trigger_learns_background_only_when_still(trigger_cfg, helpers):
    t = ItemTrigger(trigger_cfg)
    moving = [helpers.item(x=60 * i) for i in range(6)]  # hand moving at start-up
    assert not any(t.update(f) for f in moving)
    assert not any(t.update(helpers.empty()) for _ in range(5))  # now still and empty
    assert sum(t.update(f) for f in [helpers.item()] * 8) == 1


def test_trigger_relearns_after_permanent_scene_change(trigger_cfg, helpers):
    cfg = replace(trigger_cfg, relearn_frames=10)
    t = ItemTrigger(cfg)
    t.set_background(helpers.empty())
    moved = np.full((480, 640, 3), 120, dtype=np.uint8)  # camera moved / light switched
    # The whole view changed, so it touches the border: edge wait (45) + relearn (10).
    fired = [t.update(moved) for _ in range(80)]
    assert sum(fired) == 1  # the change itself looks like one item (unavoidable)
    assert t.state == State.EMPTY  # but it no longer waits forever
    item = moved.copy()
    item[200:320, 300:420] = (30, 200, 220)
    assert sum(t.update(f) for f in [moved] * 3 + [item] * 8) == 1


def test_trigger_does_not_relearn_while_item_is_still_there(trigger_cfg, helpers):
    t = ItemTrigger(replace(trigger_cfg, relearn_frames=50))
    t.set_background(helpers.empty())
    assert sum(t.update(helpers.item()) for _ in range(30)) == 1
    assert t.state == State.WAIT_CLEAR
    t.update(helpers.empty())
    assert t.state == State.EMPTY


def test_trigger_item_left_too_long_then_removed_is_not_counted_again(trigger_cfg, helpers):
    t = ItemTrigger(replace(trigger_cfg, relearn_frames=10))
    t.set_background(helpers.empty())
    fired = [t.update(helpers.item()) for _ in range(30)]  # item stays: relearn happens
    assert sum(fired) == 1
    assert t.ready and t.state == State.EMPTY  # the item is now the background
    assert not any(t.update(helpers.empty()) for _ in range(10))  # item taken away
    assert t.state == State.EMPTY
    assert sum(t.update(helpers.item(x=100)) for _ in range(8)) == 1  # next item counts


def test_trigger_counts_item_swapped_without_emptying(trigger_cfg, helpers):
    t = ItemTrigger(trigger_cfg)
    t.set_background(helpers.empty())
    a = helpers.item(x=100, y=100, size=250)
    b = a.copy()
    b[100:350, 100:350] = (250, 250, 250)  # another (white) item in the same place
    hold = trigger_cfg.swap_hold_frames
    fired = [t.update(f) for f in [a] * (hold + 8) + [b] * 8]
    assert sum(fired) == 2
    # the same change right after the capture (gate opening under the item) is not an item
    t = ItemTrigger(trigger_cfg)
    t.set_background(helpers.empty())
    assert sum(t.update(f) for f in [a] * 8 + [b] * 8) == 1


def test_trigger_ignores_small_nudge_of_same_item(trigger_cfg, helpers):
    t = ItemTrigger(trigger_cfg)
    t.set_background(helpers.empty())
    a = helpers.item(x=100, y=100, size=250)
    nudged = helpers.item(x=110, y=104, size=250)  # moved a few pixels
    assert sum(t.update(f) for f in [a] * 8 + [nudged] * 8) == 1


def test_trigger_does_not_recount_item_turned_around(trigger_cfg, helpers):
    t = ItemTrigger(trigger_cfg)
    t.set_background(helpers.empty())
    a = helpers.empty()
    a[100:350, 100:225] = (30, 200, 220)  # two-coloured item
    a[100:350, 225:350] = (200, 60, 30)
    turned = helpers.empty()  # same item turned: colours swap sides
    turned[100:350, 100:225] = (200, 60, 30)
    turned[100:350, 225:350] = (30, 200, 220)
    assert sum(t.update(f) for f in [a] * 8 + [turned] * 8) == 1


def test_item_box_finds_the_item(trigger_cfg, helpers):
    t = ItemTrigger(trigger_cfg)
    t.set_background(helpers.empty())
    box = t.item_box(helpers.item(x=300, y=200, size=120), margin=0.0)
    assert box is not None
    x0, y0, x1, y1 = box
    assert x0 <= 300 and y0 <= 200 and x1 >= 420 and y1 >= 320  # covers the item
    assert (x1 - x0) < 640 * 0.4 and (y1 - y0) < 480 * 0.4  # but not the whole chamber
    assert t.item_box(helpers.empty()) is None


def test_trigger_follows_slow_light_drift(trigger_cfg, helpers):
    t = ItemTrigger(trigger_cfg)
    t.set_background(helpers.empty())
    drift = [np.full((480, 640, 3), 40 + i // 2, dtype=np.uint8) for i in range(120)]
    assert not any(t.update(f) for f in drift)  # +60 brightness, slowly: no item
    item = drift[-1].copy()
    item[200:320, 300:420] = (30, 200, 220)
    assert sum(t.update(f) for f in [drift[-1]] * 3 + [item] * 8) == 1


def _arm(frame, x1=320, y0=210, y1=270):
    """An arm reaching in from the left border of the chamber."""
    f = frame.copy()
    f[y0:y1, 0:x1] = (90, 120, 170)
    return f


def test_trigger_waits_until_the_arm_is_gone(trigger_cfg, helpers):
    t = ItemTrigger(replace(trigger_cfg, edge_wait_frames=45))
    t.set_background(helpers.empty())
    item = helpers.item(x=300, y=200, size=120)
    held = [t.update(_arm(item)) for _ in range(20)]  # hand holds the item still
    assert not any(held) and t.arm_in_view
    after = [t.update(item) for _ in range(10)]  # hand leaves, item lies alone
    assert sum(after) == 1 and not t.arm_in_view
    assert not any(t.update(item) for _ in range(20))  # counted once


def test_trigger_captures_item_lying_on_the_border_after_a_while(trigger_cfg, helpers):
    t = ItemTrigger(replace(trigger_cfg, edge_wait_frames=10))
    t.set_background(helpers.empty())
    big = helpers.item(x=0, y=150, size=200)  # item touches the ROI border
    fired = [t.update(big) for _ in range(30)]
    assert sum(fired) == 1
    assert fired.index(True) >= 10  # only after the edge wait


def test_trigger_sees_coloured_item_on_floor_of_same_brightness(trigger_cfg):
    floor = np.full((480, 640, 3), 128, dtype=np.uint8)
    item = floor.copy()
    item[200:320, 300:420] = (200, 100, 110)  # grey level ~114: only 14 from the floor
    t = ItemTrigger(trigger_cfg)
    t.set_background(floor)
    assert sum(t.update(f) for f in [floor] * 3 + [item] * 8) == 1


def test_trigger_item_lying_at_start_up_is_not_counted_when_taken_away(trigger_cfg, helpers):
    """Something lay on the floor while the background was learned: taking it away must not
    count the bare floor as an item (live 9 Dec: empty floor sent as "paper 0.98")."""
    t = ItemTrigger(trigger_cfg)
    for _ in range(8):
        t.update(helpers.item())  # learned with the item in it
    assert t.ready
    fired = [t.update(helpers.empty()) for _ in range(20)]
    assert sum(fired) == 0
    assert t.state == State.EMPTY


def test_trigger_next_item_is_caught_after_a_start_up_item_was_taken_away(trigger_cfg, helpers):
    t = ItemTrigger(trigger_cfg)
    for _ in range(8):
        t.update(helpers.item())
    for _ in range(20):
        t.update(helpers.empty())
    # the same kind of item put back is a real new item now
    assert sum(t.update(f) for f in [helpers.item()] * 8) == 1


def test_trigger_plain_item_on_textured_floor_is_still_an_item(trigger_cfg):
    """A flat sheet covering a wrinkled / patterned floor makes the view plainer, but it does
    not look like the floor around it: it is an item, not something taken away."""
    rng = np.random.default_rng(1)
    floor = np.full((480, 640, 3), (150, 90, 60), dtype=np.uint8)  # blue-ish cloth
    floor = np.clip(floor + rng.integers(-30, 30, (480, 640, 1)), 0, 255).astype(np.uint8)
    sheet = floor.copy()
    sheet[180:320, 240:420] = (235, 235, 235)
    t = ItemTrigger(trigger_cfg)
    t.set_background(floor)
    assert sum(t.update(f) for f in [floor] * 3 + [sheet] * 8) == 1


def _kraft(gain=1.0):
    """Matte brown floor with a light fall-off to one side (BGR)."""
    ramp = np.linspace(1.0, 0.85, 640)[None, :, None]
    floor = np.array([110, 150, 185], np.float32) * ramp * np.ones((480, 1, 1))
    return np.clip(floor * gain, 0, 255).astype(np.uint8)


def test_trigger_light_change_on_the_empty_floor_is_not_an_item(trigger_cfg):
    for gain in (0.7, 0.85, 1.15, 1.3):
        t = ItemTrigger(trigger_cfg)
        t.set_background(_kraft())
        assert not any(t.update(_kraft(gain)) for _ in range(80)), gain
        item = _kraft(gain)
        item[200:320, 300:420] = (30, 200, 220)
        assert sum(t.update(item) for _ in range(8)) == 1, gain  # next item still caught


def test_trigger_item_that_changes_the_exposure_is_still_an_item(trigger_cfg):
    t = ItemTrigger(trigger_cfg)
    t.set_background(_kraft())
    item = _kraft(0.8)  # a bright item makes the camera darken the whole view
    item[200:320, 300:420] = (240, 240, 240)
    assert sum(t.update(item) for _ in range(80)) == 1


def test_trigger_white_sheet_covering_the_brown_floor_is_still_an_item(trigger_cfg):
    t = ItemTrigger(trigger_cfg)
    t.set_background(_kraft())
    sheet = np.full((480, 640, 3), 235, np.uint8)
    assert sum(t.update(sheet) for _ in range(80)) == 1
