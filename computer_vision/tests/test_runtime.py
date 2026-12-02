import json
from dataclasses import replace
from datetime import date, timedelta

import numpy as np

from smartbin_vision.config import load_config
from smartbin_vision.io_utils import imread, imwrite
from smartbin_vision.output import CallbackSink
from smartbin_vision.pipeline import VisionPipeline
from smartbin_vision.preprocess import softmax, to_model_input
from smartbin_vision.privacy import FaceGuard
from smartbin_vision.storage import RuntimeStore
from smartbin_vision.trigger import ItemTrigger, State
from smartbin_vision.types import UNCERTAIN


# ---------------------------------------------------------------- io (Windows paths)
def test_unicode_path_roundtrip(tmp_path):
    p = tmp_path / "Masaüstü" / "çöp_şişe.jpg"
    img = np.random.randint(0, 255, (32, 48, 3), dtype=np.uint8)
    imwrite(p, img)
    back = imread(p)
    assert back is not None and back.shape == img.shape


# ---------------------------------------------------------------- trigger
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
    fired = [t.update(moved) for _ in range(30)]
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
    fired = [t.update(f) for f in [a] * 8 + [b] * 8]
    assert sum(fired) == 2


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


# ---------------------------------------------------------------- preprocess
def test_model_input_shape_and_norm():
    x = to_model_input(np.zeros((100, 80, 3), dtype=np.uint8), 224)
    assert x.shape == (1, 3, 224, 224) and x.dtype == np.float32
    assert x.mean() < 0  # black image is below ImageNet mean


def test_softmax_sums_to_one():
    p = softmax(np.array([2.0, 1.0, 0.1]))
    assert abs(p.sum() - 1) < 1e-6 and p.argmax() == 0


# ---------------------------------------------------------------- pipeline
def _pipeline(helpers, frames, outputs, tmp_path, threshold=0.7):
    cfg = load_config()
    cfg = replace(
        cfg,
        roi=(0.0, 0.0, 1.0, 1.0),
        model=replace(cfg.model, confidence_threshold=threshold, max_retakes=2),
        trigger=replace(cfg.trigger, stable_frames=3),
    )
    got = []
    store = RuntimeStore(tmp_path, store_images=True, retention_days=30)
    pipe = VisionPipeline(
        cfg,
        helpers.ListSource(frames),
        helpers.FixedClassifier(outputs),
        CallbackSink(got.append),
        store,
        FaceGuard(False),
    )
    return pipe, got, store


def test_pipeline_end_to_end(helpers, tmp_path):
    frames = [helpers.empty()] * 6 + [helpers.item()] * 8 + [helpers.empty()] * 3
    pipe, got, store = _pipeline(helpers, frames, [(0.05, 0.9, 0.05)], tmp_path)
    assert pipe.run() == 1
    r = got[0]
    assert r.label == "plastic" and r.retakes == 0 and r.item_id == 1
    line = json.loads(store.results_file.read_text(encoding="utf-8").strip())
    assert line["label"] == "plastic"
    assert len(list((tmp_path / "images").rglob("*.jpg"))) == 1


def test_pipeline_retakes_then_uncertain(helpers, tmp_path):
    frames = [helpers.empty()] * 6 + [helpers.item()] * 12
    low = (0.4, 0.35, 0.25)
    pipe, got, _ = _pipeline(helpers, frames, [low, low, low], tmp_path)
    pipe.run(max_items=1)
    assert got[0].label == UNCERTAIN and got[0].retakes == 2


def test_pipeline_retake_recovers(helpers, tmp_path):
    frames = [helpers.empty()] * 6 + [helpers.item()] * 12
    pipe, got, _ = _pipeline(helpers, frames, [(0.5, 0.3, 0.2), (0.05, 0.05, 0.9)], tmp_path)
    pipe.run(max_items=1)
    assert got[0].label == "metal" and got[0].retakes == 1


# ---------------------------------------------------------------- storage
def test_retention_purges_old_folders(tmp_path):
    store = RuntimeStore(tmp_path, retention_days=30)
    today = date(2026, 12, 1)
    for d in (today, today - timedelta(days=10), today - timedelta(days=45)):
        (store.images_dir / d.isoformat()).mkdir(parents=True)
    assert store.purge_old_images(today) == 1
    assert len(list(store.images_dir.iterdir())) == 2


def _fake_guard(monkeypatch, pattern, grace):
    guard = FaceGuard(enabled=True, grace_frames=grace, scope="frame")
    seq = iter(pattern)
    monkeypatch.setattr(
        guard, "_detect", lambda frame: [(0.0, 0.0, 10.0, 10.0)] if next(seq) else []
    )
    return guard


def test_face_guard_logs_once_per_appearance(caplog, monkeypatch):
    pattern = [True, True, False, False, False, True]
    guard = _fake_guard(monkeypatch, pattern, grace=1)
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    with caplog.at_level("INFO", logger="smartbin_vision.privacy"):
        results = [guard.contains_face(frame) for _ in pattern]
    assert results == [True, True, True, False, False, True]
    msgs = [r.message for r in caplog.records]
    assert sum("face in the ROI" in m for m in msgs) == 2
    assert sum("face left" in m for m in msgs) == 1


def test_face_guard_bridges_missed_detections(monkeypatch):
    pattern = [True, False, True, False, False, True] + [False] * 4
    guard = _fake_guard(monkeypatch, pattern, grace=3)
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    results = [guard.contains_face(frame) for _ in pattern]
    assert results[:9] == [True] * 9 and results[9] is False


def test_run_window_shows_trigger_and_result(helpers, tmp_path, monkeypatch):
    import cv2

    from smartbin_vision.cli import _run_with_window

    shown = []
    monkeypatch.setattr(cv2, "imshow", lambda name, img: shown.append(img.shape))
    monkeypatch.setattr(cv2, "waitKey", lambda ms: -1)
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)
    frames = [helpers.empty()] * 6 + [helpers.item()] * 8 + [helpers.empty()] * 3
    pipe, got, _ = _pipeline(helpers, frames, [(0.1, 0.8, 0.1)], tmp_path)
    assert _run_with_window(pipe, max_items=None) == 1
    assert got[0].label == "plastic" and pipe.last_result is got[0]
    assert shown and shown[0] == (480, 640, 3)


def test_pipeline_classifies_the_item_crop(helpers, tmp_path, monkeypatch):
    frames = [helpers.empty()] * 6 + [helpers.item(x=300, y=200, size=120)] * 8
    pipe, got, _ = _pipeline(helpers, frames, [(0.1, 0.8, 0.1)], tmp_path)
    seen = []
    predict = pipe.classifier.predict
    monkeypatch.setattr(
        pipe.classifier, "predict", lambda img: (seen.append(img.shape), predict(img))[1]
    )
    pipe.run(max_items=1)
    assert got and seen
    h, w = seen[0][:2]
    assert h < 480 * 0.5 and w < 640 * 0.5  # the model saw the item, not the chamber


def test_pipeline_skips_dark_chamber(helpers, tmp_path):
    dark = np.zeros((480, 640, 3), dtype=np.uint8)
    frames = [helpers.empty()] * 6 + [dark] * 10 + [helpers.empty()] * 3
    pipe, got, _ = _pipeline(helpers, frames, [(0.9, 0.05, 0.05)], tmp_path)
    pipe.run()
    assert got == []  # lights out is not an item
    assert pipe.too_dark is False  # light came back at the end


def test_class_threshold_makes_unsure_paper_uncertain(helpers, tmp_path):
    frames = [helpers.empty()] * 6 + [helpers.item()] * 12
    pipe, got, _ = _pipeline(helpers, frames, [(0.8, 0.1, 0.1)], tmp_path)
    pipe.cfg = replace(pipe.cfg, model=replace(pipe.cfg.model, class_thresholds={"paper": 0.85}))
    pipe.run(max_items=1)
    assert got[0].label == UNCERTAIN and got[0].retakes == 2  # 0.80 paper is not enough


def test_class_threshold_does_not_touch_other_classes(helpers, tmp_path):
    frames = [helpers.empty()] * 6 + [helpers.item()] * 12
    pipe, got, _ = _pipeline(helpers, frames, [(0.1, 0.1, 0.8)], tmp_path)
    pipe.cfg = replace(pipe.cfg, model=replace(pipe.cfg.model, class_thresholds={"paper": 0.85}))
    pipe.run(max_items=1)
    assert got[0].label == "metal"
