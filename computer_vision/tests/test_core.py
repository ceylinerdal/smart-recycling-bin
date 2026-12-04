import json

import cv2
import numpy as np
import pytest

from smartbin_vision.camera import FolderCamera
from smartbin_vision.config import load_config
from smartbin_vision.privacy import FaceGuard, crop_roi
from smartbin_vision.types import ClassificationResult


def test_config_loads_defaults():
    cfg = load_config()
    assert "paper" in cfg.classes
    assert 0 < cfg.model.confidence_threshold < 1
    assert cfg.model.providers == ("CPUExecutionProvider",)


def test_config_providers_override_is_tuple(tmp_path):
    extra = tmp_path / "extra.yaml"
    extra.write_text("model:\n  providers: [CoreMLExecutionProvider, CPUExecutionProvider]\n")
    cfg = load_config(extra)
    assert cfg.model.providers == ("CoreMLExecutionProvider", "CPUExecutionProvider")


def test_crop_roi_shape():
    frame = np.zeros((100, 200, 3), dtype=np.uint8)
    crop = crop_roi(frame, (0.25, 0.1, 0.5, 0.8))
    assert crop.shape == (80, 100, 3)


def test_crop_roi_rejects_empty():
    frame = np.zeros((100, 200, 3), dtype=np.uint8)
    with pytest.raises(ValueError):
        crop_roi(frame, (0.5, 0.5, 0.0, 0.0))


@pytest.mark.parametrize("detector", ["yunet", "haar"])
def test_face_guard_blank_frame_has_no_face(detector):
    guard = FaceGuard(enabled=True, detector=detector)
    assert guard.contains_face(np.zeros((720, 1280, 3), dtype=np.uint8)) is False


def test_face_guard_defaults_to_yunet_from_config():
    guard = FaceGuard.from_config(load_config())
    assert guard.detector == "yunet"


def _guard_with_faces(monkeypatch, faces, **kw):
    guard = FaceGuard(enabled=True, grace_frames=0, roi=(0.25, 0.25, 0.5, 0.5), **kw)
    monkeypatch.setattr(guard, "_detect", lambda frame: faces)
    return guard


FRAME = np.zeros((400, 400, 3), dtype=np.uint8)  # ROI = pixels 100..300 in x and y


def test_face_outside_roi_does_not_block(monkeypatch):
    guard = _guard_with_faces(monkeypatch, [(0.0, 0.0, 40.0, 40.0)])  # top-left corner
    assert guard.contains_face(FRAME) is False
    assert guard.last_faces  # still detected, shown in the preview


def test_face_inside_roi_blocks(monkeypatch):
    guard = _guard_with_faces(monkeypatch, [(150.0, 150.0, 60.0, 60.0)])
    assert guard.contains_face(FRAME) is True


def test_face_near_roi_blocks_because_of_margin(monkeypatch):
    # box ends at x=90, 10 px before the ROI; 25 % margin (10 px) makes it touch
    guard = _guard_with_faces(monkeypatch, [(50.0, 150.0, 40.0, 40.0)], margin=0.3)
    assert guard.contains_face(FRAME) is True
    guard = _guard_with_faces(monkeypatch, [(50.0, 150.0, 40.0, 40.0)], margin=0.0)
    assert guard.contains_face(FRAME) is False


def test_face_scope_frame_blocks_anywhere(monkeypatch):
    guard = _guard_with_faces(monkeypatch, [(0.0, 0.0, 40.0, 40.0)], scope="frame")
    assert guard.contains_face(FRAME) is True


def test_face_guard_rejects_unknown_detector():
    with pytest.raises(ValueError):
        FaceGuard(enabled=True, detector="magic")


def test_folder_camera_plays_images(tmp_path):
    for i in range(3):
        cv2.imwrite(str(tmp_path / f"{i}.jpg"), np.full((10, 10, 3), i * 50, dtype=np.uint8))
    cam = FolderCamera(tmp_path)
    frames = [cam.read() for _ in range(4)]
    assert all(f is not None for f in frames[:3]) and frames[3] is None


def test_result_json_has_no_image():
    r = ClassificationResult(
        item_id=1,
        label="metal",
        confidence=0.9,
        probs={"paper": 0.05, "plastic": 0.05, "metal": 0.9},
    )
    data = json.loads(r.to_json())
    assert data["label"] == "metal" and "image" not in data


def test_classify_paths_labels_photos_and_checks_class_folder(tmp_path):
    from smartbin_vision.cli import classify_paths

    class Always:
        def predict(self, img):
            return {"paper": 0.1, "plastic": 0.1, "metal": 0.8}

    for cls in ("metal", "paper"):
        folder = tmp_path / cls / "item1"
        folder.mkdir(parents=True)
        cv2.imwrite(str(folder / "a.jpg"), np.zeros((20, 20, 3), np.uint8))
    rows = classify_paths([tmp_path], Always(), ("paper", "plastic", "metal"))
    assert {(r["truth"], r["label"]) for r in rows} == {("metal", "metal"), ("paper", "metal")}


def test_roi_from_points_any_drag_direction_and_clamped():
    from smartbin_vision.privacy import roi_from_points

    assert roi_from_points((160, 120), (480, 360), 640, 480) == (0.25, 0.25, 0.5, 0.5)
    assert roi_from_points((480, 360), (160, 120), 640, 480) == (0.25, 0.25, 0.5, 0.5)
    assert roi_from_points((-50, -50), (700, 500), 640, 480) == (0.0, 0.0, 1.0, 1.0)


def test_roi_from_points_ignores_a_click():
    from smartbin_vision.privacy import roi_from_points

    assert roi_from_points((100, 100), (103, 300), 640, 480) is None


def test_save_local_roi_replaces_line_and_keeps_comments(tmp_path):
    from smartbin_vision.config import save_local_roi

    local = tmp_path / "local.yaml"
    local.write_text(
        "# my laptop\ncamera:\n  index: 1   # webcam\n\nroi: [0.30, 0.50, 0.40, 0.45]\n"
    )
    save_local_roi((0.1, 0.2, 0.3, 0.4), local)
    text = local.read_text()
    assert "# my laptop" in text and "index: 1   # webcam" in text
    assert text.count("roi:") == 1 and "roi: [0.100, 0.200, 0.300, 0.400]" in text
    assert load_config(local).roi == (0.1, 0.2, 0.3, 0.4)


def test_save_local_roi_creates_or_appends(tmp_path):
    from smartbin_vision.config import save_local_roi

    new = tmp_path / "configs" / "local.yaml"
    save_local_roi((0.0, 0.0, 1.0, 1.0), new)
    assert load_config(new).roi == (0.0, 0.0, 1.0, 1.0)
    other = tmp_path / "other.yaml"
    other.write_text("camera:\n  index: 1\n")
    save_local_roi((0.2, 0.2, 0.5, 0.5), other)
    assert load_config(other).camera.index == 1 and load_config(other).roi == (0.2, 0.2, 0.5, 0.5)


def test_save_local_roi_rejects_bad_values(tmp_path):
    from smartbin_vision.config import save_local_roi

    with pytest.raises(ValueError):
        save_local_roi((0.5, 0.5, 1.5, 0.2), tmp_path / "local.yaml")


def test_classify_reports_items_with_mistakes(tmp_path):
    from smartbin_vision.cli import classify_paths, item_mistakes

    class ByBrightness:
        """Bright photos -> paper, dark ones -> metal."""

        def predict(self, img):
            p = 0.9 if img.mean() > 100 else 0.05
            return {"paper": p, "plastic": 0.05, "metal": 0.95 - p}

    def save(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), np.full((20, 20, 3), value, np.uint8))

    own = tmp_path / "own"
    save(own / "metal" / "metal_i001_20261202_100000_001.jpg", 200)  # wrong
    save(own / "metal" / "metal_i001_20261202_100001_002.jpg", 10)
    save(own / "metal" / "metal_i002_20261202_100002_003.jpg", 10)
    save(own / "paper" / "paper_i003_20261202_100003_004.jpg", 200)
    phone = tmp_path / "phone"
    save(phone / "metal" / "blue_can" / "IMG_1.jpg", 200)  # wrong
    save(phone / "metal" / "blue_can" / "IMG_2.jpg", 200)  # wrong
    save(phone / "metal" / "loose.jpg", 10)  # no item

    rows = classify_paths([tmp_path], ByBrightness(), ("paper", "plastic", "metal"))
    assert {r["item"] for r in rows} == {"i001", "i002", "i003", "blue_can", None}
    assert item_mistakes(rows) == [
        {"truth": "metal", "item": "blue_can", "photos": 2, "wrong": 2, "as": "paper"},
        {"truth": "metal", "item": "i001", "photos": 2, "wrong": 1, "as": "paper"},
    ]


def test_paste_inset_draws_model_view_in_corner():
    from smartbin_vision.cli import _paste_inset

    view = np.zeros((480, 640, 3), np.uint8)
    _paste_inset(view, np.full((50, 30, 3), 200, np.uint8))
    assert view[100, 640 - 100].tolist() == [200, 200, 200]  # inside the inset
    assert view[300, 100].tolist() == [0, 0, 0]  # rest of the view untouched
    tiny = np.zeros((100, 100, 3), np.uint8)
    _paste_inset(tiny, np.full((50, 30, 3), 200, np.uint8))  # too small: nothing drawn
    assert tiny.max() == 0


def test_keyboard_roi_moves_resizes_and_stays_in_frame():
    from smartbin_vision.privacy import nudge_roi

    roi = (0.40, 0.40, 0.20, 0.20)
    assert nudge_roi(roi, "k") == (0.40, 0.42, 0.20, 0.20)  # down
    assert nudge_roi(roi, "j") == (0.38, 0.40, 0.20, 0.20)  # left
    assert nudge_roi(roi, "+") == (0.38, 0.38, 0.24, 0.24)  # grows around the centre
    assert nudge_roi(roi, "-") == (0.42, 0.42, 0.16, 0.16)
    assert nudge_roi(roi, "x") == roi
    assert nudge_roi((0.0, 0.0, 0.2, 0.2), "i") == (0.0, 0.0, 0.2, 0.2)  # clamped at the top
    assert nudge_roi((0.85, 0.5, 0.15, 0.2), "l") == (0.85, 0.5, 0.15, 0.2)  # right edge
    assert nudge_roi((0.0, 0.0, 0.05, 0.05), "-") == (0.0, 0.0, 0.05, 0.05)  # minimum size
    big = (0.0, 0.0, 1.0, 1.0)
    assert nudge_roi(big, "+") == big


def test_key_names_cover_caps_lock_and_arrows():
    from smartbin_vision.privacy import key_name

    assert key_name(-1) == ""
    assert key_name(ord("k")) == key_name(ord("K")) == "k"
    assert key_name(63233) == "k" and key_name(2621440) == "k"  # arrow down: macOS, Windows
    assert key_name(63234) == "j" and key_name(65363) == "l"
    assert key_name(ord("+")) == "+"


def test_typed_roi_must_fit_the_frame():
    import pytest

    from smartbin_vision.privacy import check_roi

    assert check_roi((0.3, 0.55, 0.4, 0.35)) == (0.3, 0.55, 0.4, 0.35)
    for bad in [(0.3, 0.7, 0.4, 0.4), (0.3, 0.5, 0.01, 0.3), (-0.1, 0.5, 0.3, 0.3), (0.1, 0.2)]:
        with pytest.raises(ValueError):
            check_roi(bad)
