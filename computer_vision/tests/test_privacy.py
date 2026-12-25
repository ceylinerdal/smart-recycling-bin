"""KVKK: ROI crop, face guard, ROI drawing / keys."""

import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest

from smartbin_vision import privacy
from smartbin_vision.config import load_config
from smartbin_vision.privacy import FaceGuard, crop_roi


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


@pytest.mark.parametrize("detector", ["yunet", "haar"])
def test_face_guard_loads_from_non_ascii_path(detector, tmp_path, monkeypatch):
    """Windows: OpenCV cannot open files under e.g. C:\\Users\\Öğrenci. Other systems can, so
    the test also makes OpenCV refuse such paths everywhere."""
    folder = tmp_path / "Öğrenci İş Masaüstü"
    folder.mkdir()
    cascades = Path(cv2.data.haarcascades)  # pyright: ignore[reportAttributeAccessIssue]
    shutil.copy(privacy.YUNET_MODEL, folder)
    shutil.copy(cascades / "haarcascade_frontalface_default.xml", folder)
    monkeypatch.setattr(privacy, "YUNET_MODEL", folder / privacy.YUNET_MODEL.name)
    monkeypatch.setattr(cv2.data, "haarcascades", f"{folder}/")  # pyright: ignore[reportAttributeAccessIssue]

    def ascii_only(real):
        def call(*args):
            if args and isinstance(args[0], str) and not args[0].isascii():
                raise cv2.error(f"cannot open {args[0]}")
            return real(*args)

        return call

    monkeypatch.setattr(cv2, "CascadeClassifier", ascii_only(cv2.CascadeClassifier))
    monkeypatch.setattr(cv2.FaceDetectorYN, "create", ascii_only(cv2.FaceDetectorYN.create))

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


def test_roi_from_points_any_drag_direction_and_clamped():
    from smartbin_vision.privacy import roi_from_points

    assert roi_from_points((160, 120), (480, 360), 640, 480) == (0.25, 0.25, 0.5, 0.5)
    assert roi_from_points((480, 360), (160, 120), 640, 480) == (0.25, 0.25, 0.5, 0.5)
    assert roi_from_points((-50, -50), (700, 500), 640, 480) == (0.0, 0.0, 1.0, 1.0)


def test_roi_from_points_ignores_a_click():
    from smartbin_vision.privacy import roi_from_points

    assert roi_from_points((100, 100), (103, 300), 640, 480) is None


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
