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
from smartbin_vision.types import UNCERTAIN, ClassificationResult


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


# ---------------------------------------------------------------- preprocess
def test_model_input_shape_and_norm():
    x = to_model_input(np.zeros((100, 80, 3), dtype=np.uint8), 224)
    assert x.shape == (1, 3, 224, 224) and x.dtype == np.float32
    assert x.mean() < 0  # black image is below ImageNet mean


def test_softmax_sums_to_one():
    p = softmax(np.array([2.0, 1.0, 0.1]))
    assert abs(p.sum() - 1) < 1e-6 and p.argmax() == 0


# ---------------------------------------------------------------- pipeline
def _pipeline(helpers, frames, outputs, tmp_path, threshold=0.7, early_frames=0):
    """Pipeline on a frame list. Early decision is off unless asked for, so the other tests
    check the normal path (still photo, threshold, retakes)."""
    cfg = load_config()
    cfg = replace(
        cfg,
        roi=(0.0, 0.0, 1.0, 1.0),
        model=replace(
            cfg.model,
            confidence_threshold=threshold,
            max_retakes=2,
            early_frames=early_frames,
            early_margin=0.05,
            class_thresholds={},
        ),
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
    pipe, got, _ = _pipeline(helpers, frames, [(0.05, 0.9, 0.05)], tmp_path)
    assert _run_with_window(pipe, max_items=None) == 1
    assert got[0].label == "plastic" and pipe.last_result is got[0]
    assert shown and shown[0] == (480, 640, 3)


def test_run_window_marks_the_item_live_before_the_photo(helpers, tmp_path, monkeypatch):
    import cv2

    from smartbin_vision.cli import _run_with_window

    texts: list[str] = []
    real_put = cv2.putText
    monkeypatch.setattr(cv2, "imshow", lambda name, img: None)
    monkeypatch.setattr(cv2, "waitKey", lambda ms: -1)
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)
    monkeypatch.setattr(
        cv2,
        "putText",
        lambda img, text, *a, **k: (texts.append(text), real_put(img, text, *a, **k)),
    )
    # only one item frame: too short to be captured, but it must be boxed AND labelled at
    # once (on screen only: nothing is sent to the backend)
    frames = [helpers.empty()] * 6 + [helpers.item()] + [helpers.empty()] * 3
    pipe, got, _ = _pipeline(helpers, frames, [(0.05, 0.9, 0.05)], tmp_path)
    _run_with_window(pipe, max_items=None)
    assert got == []
    assert [s for s in texts if s.startswith("ITEM")] == ["ITEM PLASTIC 0.90"]


def test_run_window_live_label_can_be_switched_off(helpers, tmp_path, monkeypatch):
    import dataclasses

    import cv2

    from smartbin_vision.cli import _run_with_window

    texts: list[str] = []
    real_put = cv2.putText
    monkeypatch.setattr(cv2, "imshow", lambda name, img: None)
    monkeypatch.setattr(cv2, "waitKey", lambda ms: -1)
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)
    monkeypatch.setattr(
        cv2,
        "putText",
        lambda img, text, *a, **k: (texts.append(text), real_put(img, text, *a, **k)),
    )
    frames = [helpers.empty()] * 6 + [helpers.item()] + [helpers.empty()] * 3
    pipe, got, _ = _pipeline(helpers, frames, [(0.05, 0.9, 0.05)], tmp_path)
    model = dataclasses.replace(pipe.cfg.model, live_label_every=0)
    pipe.cfg = dataclasses.replace(pipe.cfg, model=model)
    _run_with_window(pipe, max_items=None)
    assert [s for s in texts if s.startswith("ITEM")] == ["ITEM"]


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


def test_live_label_uses_the_same_thresholds_as_the_pipeline():
    from smartbin_vision.classifier import live_label

    text, sure = live_label({"paper": 0.05, "plastic": 0.04, "metal": 0.91}, 0.70)
    assert sure and text.startswith("metal 0.91") and "plastic 0.04" in text
    text, sure = live_label({"paper": 0.75, "plastic": 0.15, "metal": 0.10}, 0.70, {"paper": 0.8})
    assert not sure and text.startswith("uncertain (paper) 0.75")
    _, sure = live_label({"paper": 0.30, "plastic": 0.35, "metal": 0.35}, 0.70)
    assert not sure


def test_try_load_onnx_without_model_returns_none(tmp_path):
    from smartbin_vision.classifier import try_load_onnx

    assert try_load_onnx(tmp_path / "missing.onnx") is None


def test_purge_all_images_keeps_results_and_dataset(tmp_path):
    store = RuntimeStore(tmp_path / "runtime")
    dataset = tmp_path / "data" / "raw" / "own" / "paper" / "paper_i001.jpg"
    dataset.parent.mkdir(parents=True)
    dataset.write_bytes(b"x")
    result = ClassificationResult(item_id=1, label="paper", confidence=0.9, probs={"paper": 0.9})
    img = np.zeros((10, 10, 3), np.uint8)
    store.save(result, img)
    (store.images_dir / "2026-11-01").mkdir()
    (store.images_dir / "2026-11-01" / "000001_metal.jpg").write_bytes(b"x")
    assert store.purge_all_images() == 2
    assert not store.images_dir.exists()
    assert store.results_file.exists() and dataset.exists()
    assert store.purge_all_images(results=True) == 0
    assert not store.results_file.exists()


def test_run_window_asks_for_the_true_class_after_each_result(helpers, tmp_path, monkeypatch):
    import cv2

    from smartbin_vision.cli import _ask_truth, _run_with_window

    monkeypatch.setattr(cv2, "imshow", lambda name, img: None)
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)
    keys = iter([ord("z"), ord("l")])  # an unknown key is ignored, then l = plastic
    monkeypatch.setattr(cv2, "waitKey", lambda ms: next(keys) if ms == 0 else -1)
    frames = [helpers.empty()] * 6 + [helpers.item()] * 8 + [helpers.empty()] * 3
    pipe, _, _ = _pipeline(helpers, frames, [(0.05, 0.9, 0.05)], tmp_path)
    answers = []

    def ask(view, result):
        answers.append((result.label, _ask_truth(view, result, {ord("l"): "plastic"})))
        return False  # stop after the first item

    _run_with_window(pipe, None, ask=ask)
    assert answers == [("plastic", "plastic")]


def test_tta_averages_four_views_in_one_batch():
    from smartbin_vision.classifier import OnnxClassifier

    class FakeSession:
        def __init__(self):
            self.batches = []

        def run(self, _, feeds):
            x = next(iter(feeds.values()))
            self.batches.append(x.shape[0])
            # view i gets logits that favour class i % 3
            return [
                np.array([[5.0 if c == i % 3 else 0.0 for c in range(3)] for i in range(len(x))])
            ]

    clf = OnnxClassifier.__new__(OnnxClassifier)
    clf.classes, clf.input_size, clf._input = ("paper", "plastic", "metal"), 32, "image"
    session = FakeSession()
    clf._session = session  # type: ignore[assignment]
    img = np.zeros((40, 60, 3), np.uint8)
    clf.tta = False
    single = clf.predict(img)
    clf.tta = True
    averaged = clf.predict(img)
    assert session.batches == [1, 4]
    assert max(single, key=lambda k: single[k]) == "paper" and single["paper"] > 0.9
    assert abs(sum(averaged.values()) - 1) < 1e-6
    assert averaged["paper"] > averaged["plastic"]  # views 0 and 3 favour paper
    assert abs(averaged["plastic"] - averaged["metal"]) < 1e-9


def test_roi_command_sets_and_shows_the_roi(monkeypatch, capsys):
    import smartbin_vision.config as config
    from smartbin_vision.cli import main

    saved = []
    monkeypatch.setattr(config, "save_local_roi", lambda roi, path=None: saved.append(roi) or "x")
    assert main(["roi", "0.3", "0.55", "0.4", "0.35"]) == 0
    assert saved == [(0.3, 0.55, 0.4, 0.35)]
    assert main(["roi", "0.3", "0.8", "0.4", "0.35"]) == 2  # sticks out of the frame
    assert len(saved) == 1
    assert main(["roi"]) == 0 and "roi:" in capsys.readouterr().out


def test_preview_moves_and_saves_the_roi_with_keys(monkeypatch, capsys):
    import cv2

    import smartbin_vision.camera as camera
    import smartbin_vision.config as config
    from smartbin_vision.cli import main

    class FakeCam:
        def __init__(self, cfg):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return None

        def read(self):
            return np.full((240, 320, 3), 200, np.uint8)

    saved = []
    keys = iter([63233] * 3 + [ord("K"), ord("s"), ord("q")])  # arrow down x3, K, s, q
    monkeypatch.setattr(camera, "OpenCVCamera", FakeCam)
    monkeypatch.setattr(config, "save_local_roi", lambda roi, path=None: saved.append(roi) or "x")
    monkeypatch.setattr(cv2, "imshow", lambda *a: None)
    monkeypatch.setattr(cv2, "namedWindow", lambda *a: None)
    monkeypatch.setattr(cv2, "setMouseCallback", lambda *a: None)
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)
    monkeypatch.setattr(cv2, "waitKeyEx", lambda ms: next(keys))
    start = config.load_config().roi
    assert main(["preview"]) == 0
    assert len(saved) == 1
    x, y, w, h = saved[0]
    assert (x, w, h) == start[0:1] + start[2:] and y > start[1]
    assert "(s = save)" in capsys.readouterr().out


# ---------------------------------------------------------------- early decision
def _sent_at(helpers, frames, outputs, tmp_path, early_frames):
    """Frame index (0-based) at which each message was sent."""
    pipe, got, _ = _pipeline(helpers, frames, outputs, tmp_path, early_frames=early_frames)
    sent = []
    i = 0
    while True:
        out = pipe.step()
        if out is False:
            break
        if out is not None:
            sent.append((i, out))
        i += 1
    assert [r for _, r in sent] == got
    return sent


def test_early_decision_is_faster_when_sure(helpers, tmp_path):
    frames = [helpers.empty()] * 6 + [helpers.item()] * 12 + [helpers.empty()] * 3
    sure = [(0.05, 0.05, 0.9)]
    normal = _sent_at(helpers, frames, sure, tmp_path / "a", early_frames=0)
    early = _sent_at(helpers, frames, sure, tmp_path / "b", early_frames=2)
    assert len(normal) == len(early) == 1  # one message per item either way
    assert early[0][1].label == normal[0][1].label == "metal"
    assert early[0][0] < normal[0][0]
    assert early[0][1].retakes == 0


def test_early_decision_needs_the_margin_and_agreement(helpers, tmp_path):
    frames = [helpers.empty()] * 6 + [helpers.item()] * 12 + [helpers.empty()] * 3
    # 0.72 is sure (threshold 0.70) but not by the 0.05 early margin -> normal path, same timing
    just_sure = [(0.14, 0.14, 0.72)]
    normal = _sent_at(helpers, frames, just_sure, tmp_path / "a", early_frames=0)
    early = _sent_at(helpers, frames, just_sure, tmp_path / "b", early_frames=2)
    assert [i for i, _ in early] == [i for i, _ in normal]
    # two sure looks that disagree -> no early decision either
    flip = [(0.9, 0.05, 0.05), (0.05, 0.05, 0.9), (0.9, 0.05, 0.05), (0.05, 0.05, 0.9)]
    early = _sent_at(helpers, frames, flip, tmp_path / "c", early_frames=2)
    assert len(early) == 1 and early[0][0] == normal[0][0]


def test_early_decision_counts_a_settling_item_once(helpers, tmp_path):
    # Decided early, then the item rolls on and shows another side (other colours, other
    # place) before it lies still: without re-anchoring, the swap rule would see "a different
    # item" and send a second message for the same item.
    def rolled(x, colour):
        f = helpers.empty()
        f[200:320, x : x + 120] = colour
        return f

    frames = [helpers.empty()] * 6 + [helpers.item(x=300, y=200)] * 3
    frames += [rolled(300 + d, (200, 40, 40)) for d in (10, 20, 30, 40)]
    frames += [rolled(340, (200, 40, 40))] * 40 + [helpers.empty()] * 5
    sent = _sent_at(helpers, frames, [(0.05, 0.05, 0.9)], tmp_path, early_frames=2)
    assert len(sent) == 1


def test_no_early_decision_while_the_item_touches_the_border(helpers, tmp_path):
    # item held at the ROI border (an arm reaching in): wait, never decide early
    frames = [helpers.empty()] * 6 + [helpers.item(x=0, y=200)] * 12
    pipe, got, _ = _pipeline(helpers, frames, [(0.05, 0.05, 0.9)], tmp_path, early_frames=2)
    for _ in range(6 + 12):
        pipe.step()
        assert not got or got[0].retakes == 0
        if pipe.trigger.state == "moving":
            assert not pipe.trigger.early_ok


def test_open_gate_after_a_decision_is_not_a_second_item(helpers, tmp_path):
    # Real bin: the backend opens a gate under the item (firmware: 1.5 s). The open lid looks
    # like a different item; it must not send a second message (a second gate command).
    def open_lid():
        f = helpers.empty()
        f[150:350, 220:440] = (90, 60, 120)
        return f

    frames = [helpers.empty()] * 8 + [helpers.item()] * 10
    frames += [open_lid()] * 45 + [helpers.empty()] * 15
    for early in (0, 2):
        pipe, got, _ = _pipeline(
            helpers, frames, [(0.05, 0.9, 0.05)], tmp_path / str(early), early_frames=early
        )
        pipe.run()
        assert [r.label for r in got] == ["plastic"]
