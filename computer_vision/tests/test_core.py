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
