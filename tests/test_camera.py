"""OpenCVCamera with a fake cv2.VideoCapture: reconnect after a lost frame."""

import cv2
import numpy as np
import pytest

from smartbin_vision import camera as camera_mod
from smartbin_vision.camera import FolderCamera, OpenCVCamera
from smartbin_vision.config import CameraConfig


class FakeCapture:
    """Plays a shared script of read results; each new VideoCapture is one 'reconnect'."""

    script: list[bool] = []
    opened = 0
    open_ok: list[bool] = []

    def __init__(self, *args):
        FakeCapture.opened += 1
        self._ok = FakeCapture.open_ok.pop(0) if FakeCapture.open_ok else True

    def isOpened(self):
        return self._ok

    def set(self, *args):
        return True

    def get(self, prop):
        return 0.0

    def read(self):
        ok = FakeCapture.script.pop(0) if FakeCapture.script else True
        return ok, (np.zeros((4, 4, 3), np.uint8) if ok else None)

    def release(self):
        pass


@pytest.fixture
def fake_cv2(monkeypatch):
    FakeCapture.script, FakeCapture.opened, FakeCapture.open_ok = [], 0, []
    monkeypatch.setattr(camera_mod.cv2, "VideoCapture", FakeCapture)
    monkeypatch.setattr(camera_mod.time, "sleep", lambda s: None)
    return FakeCapture


def cfg(**kw):
    return CameraConfig(warmup_frames=0, **kw)


def test_lost_frame_reconnects_and_continues(fake_cv2):
    cam = OpenCVCamera(cfg(reconnect_tries=3)).open()
    fake_cv2.script = [True, False, True]  # ok, cable glitch, ok after reopening
    assert cam.read() is not None
    assert cam.read() is not None
    assert fake_cv2.opened == 2


def test_gives_up_after_the_tries(fake_cv2):
    cam = OpenCVCamera(cfg(reconnect_tries=2)).open()
    fake_cv2.script = [False, False, False]
    assert cam.read() is None
    assert fake_cv2.opened == 3  # first open + 2 tries


def test_reopen_failure_counts_as_a_try(fake_cv2):
    cam = OpenCVCamera(cfg(reconnect_tries=2)).open()
    fake_cv2.script = [False, True]
    fake_cv2.open_ok = [False, False, True]  # unplugged: both backends fail once, then back
    assert cam.read() is not None


def test_zero_tries_stops_at_first_lost_frame(fake_cv2):
    cam = OpenCVCamera(cfg(reconnect_tries=0)).open()
    fake_cv2.script = [False]
    assert cam.read() is None
    assert fake_cv2.opened == 1


def test_camera_controls_are_left_alone_by_default(fake_cv2, monkeypatch):
    calls = []
    monkeypatch.setattr(FakeCapture, "set", lambda self, prop, value: calls.append(prop) or True)
    cam = OpenCVCamera(cfg()).open()
    assert cam.controls == {}
    assert len(calls) == 3  # width, height, fps only


def test_camera_controls_auto_switches_first_and_unsupported_reported(fake_cv2, monkeypatch):
    import cv2

    calls = []

    def fake_set(self, prop, value):
        calls.append((prop, value))
        return prop != cv2.CAP_PROP_WB_TEMPERATURE  # this camera has no white-balance control

    monkeypatch.setattr(FakeCapture, "set", fake_set)
    monkeypatch.setattr(camera_mod, "auto_exposure_value", lambda on: 0.75 if on else 0.25)
    cam = OpenCVCamera(
        cfg(auto_exposure=False, exposure=-6, auto_white_balance=False, white_balance=4500)
    ).open()
    props = [p for p, _ in calls[3:]]
    assert props == [
        cv2.CAP_PROP_AUTO_EXPOSURE,
        cv2.CAP_PROP_AUTO_WB,
        cv2.CAP_PROP_EXPOSURE,
        cv2.CAP_PROP_WB_TEMPERATURE,
    ]
    assert (cv2.CAP_PROP_AUTO_EXPOSURE, 0.25) in calls and (cv2.CAP_PROP_EXPOSURE, -6.0) in calls
    assert cam.controls == {
        "auto_exposure": True,
        "auto_white_balance": True,
        "exposure": True,
        "white_balance": False,
    }


def test_auto_exposure_values_per_backend(monkeypatch):
    from smartbin_vision import platform

    monkeypatch.setattr(platform, "IS_LINUX", True)
    assert (platform.auto_exposure_value(False), platform.auto_exposure_value(True)) == (1.0, 3.0)
    monkeypatch.setattr(platform, "IS_LINUX", False)
    assert (platform.auto_exposure_value(False), platform.auto_exposure_value(True)) == (0.25, 0.75)


def test_camera_controls_load_from_yaml(tmp_path):
    from smartbin_vision.config import load_config

    f = tmp_path / "c.yaml"
    f.write_text("camera:\n  auto_exposure: false\n  exposure: -6\n")
    cam_cfg = load_config(f).camera
    assert cam_cfg.auto_exposure is False and cam_cfg.exposure == -6
    assert cam_cfg.autofocus is None


def test_describe_cameras_reports_sizes(monkeypatch):
    class Probe:
        def __init__(self, index, *args):
            self.index = index

        def isOpened(self):
            return self.index in (0, 2)

        def read(self):
            h, w = (1080, 1920) if self.index == 0 else (720, 1280)
            return True, np.zeros((h, w, 3), np.uint8)

        def release(self):
            pass

    monkeypatch.setattr(camera_mod.cv2, "VideoCapture", Probe)
    assert camera_mod.describe_cameras(3) == [(0, 1920, 1080), (2, 1280, 720)]
    assert camera_mod.list_cameras(3) == [0, 2]


def test_folder_camera_plays_images(tmp_path):
    for i in range(3):
        cv2.imwrite(str(tmp_path / f"{i}.jpg"), np.full((10, 10, 3), i * 50, dtype=np.uint8))
    cam = FolderCamera(tmp_path)
    frames = [cam.read() for _ in range(4)]
    assert all(f is not None for f in frames[:3]) and frames[3] is None
