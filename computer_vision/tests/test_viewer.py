"""OpenCV windows (no real window: imshow / waitKey are faked): live window, prompts, preview."""

import numpy as np


def test_run_window_shows_trigger_and_result(helpers, tmp_path, monkeypatch):
    import cv2

    from smartbin_vision.viewer import run_with_window

    shown = []
    monkeypatch.setattr(cv2, "imshow", lambda name, img: shown.append(img.shape))
    monkeypatch.setattr(cv2, "waitKey", lambda ms: -1)
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)
    frames = [helpers.empty()] * 6 + [helpers.item()] * 8 + [helpers.empty()] * 3
    pipe, got, _ = helpers.pipeline(frames, [(0.05, 0.9, 0.05)], tmp_path)
    assert run_with_window(pipe, max_items=None) == 1
    assert got[0].label == "plastic" and pipe.last_result is got[0]
    assert shown and shown[0] == (480, 640, 3)


def test_run_window_marks_the_item_live_before_the_photo(helpers, tmp_path, monkeypatch):
    import cv2

    from smartbin_vision.viewer import run_with_window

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
    pipe, got, _ = helpers.pipeline(frames, [(0.05, 0.9, 0.05)], tmp_path)
    run_with_window(pipe, max_items=None)
    assert got == []
    assert [s for s in texts if s.startswith("ITEM")] == ["ITEM PLASTIC 0.90"]


def test_run_window_live_label_can_be_switched_off(helpers, tmp_path, monkeypatch):
    import dataclasses

    import cv2

    from smartbin_vision.viewer import run_with_window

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
    pipe, got, _ = helpers.pipeline(frames, [(0.05, 0.9, 0.05)], tmp_path)
    model = dataclasses.replace(pipe.cfg.model, live_label_every=0)
    pipe.cfg = dataclasses.replace(pipe.cfg, model=model)
    run_with_window(pipe, max_items=None)
    assert [s for s in texts if s.startswith("ITEM")] == ["ITEM"]


def test_run_window_asks_for_the_true_class_after_each_result(helpers, tmp_path, monkeypatch):
    import cv2

    from smartbin_vision.viewer import ask_truth, run_with_window

    monkeypatch.setattr(cv2, "imshow", lambda name, img: None)
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)
    keys = iter([ord("z"), ord("l")])  # an unknown key is ignored, then l = plastic
    monkeypatch.setattr(cv2, "waitKey", lambda ms: next(keys) if ms == 0 else -1)
    frames = [helpers.empty()] * 6 + [helpers.item()] * 8 + [helpers.empty()] * 3
    pipe, _, _ = helpers.pipeline(frames, [(0.05, 0.9, 0.05)], tmp_path)
    answers = []

    def ask(view, result):
        answers.append((result.label, ask_truth(view, result, {ord("l"): "plastic"})))
        return False  # stop after the first item

    run_with_window(pipe, None, ask=ask)
    assert answers == [("plastic", "plastic")]


def test_paste_inset_draws_model_view_in_corner():
    from smartbin_vision.viewer import paste_inset

    view = np.zeros((480, 640, 3), np.uint8)
    paste_inset(view, np.full((50, 30, 3), 200, np.uint8))
    assert view[100, 640 - 100].tolist() == [200, 200, 200]  # inside the inset
    assert view[300, 100].tolist() == [0, 0, 0]  # rest of the view untouched
    tiny = np.zeros((100, 100, 3), np.uint8)
    paste_inset(tiny, np.full((50, 30, 3), 200, np.uint8))  # too small: nothing drawn
    assert tiny.max() == 0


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
