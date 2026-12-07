from dataclasses import replace

import numpy as np
import pytest

from smartbin_vision.config import TriggerConfig, load_config
from smartbin_vision.output import CallbackSink
from smartbin_vision.pipeline import VisionPipeline
from smartbin_vision.privacy import FaceGuard
from smartbin_vision.storage import RuntimeStore


class ListSource:
    """Frame source that replays a list of frames (no camera, no files)."""

    def __init__(self, frames):
        self.frames = list(frames)

    def read(self):
        return self.frames.pop(0) if self.frames else None

    def release(self):
        pass


class FixedClassifier:
    """Returns pre-set probabilities in order (last one repeats)."""

    classes: tuple[str, ...] = ("paper", "plastic", "metal")
    version: str = "test"

    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.calls = 0

    def predict(self, img_bgr: np.ndarray) -> dict[str, float]:
        out = self.outputs[min(self.calls, len(self.outputs) - 1)]
        self.calls += 1
        return dict(zip(self.classes, out, strict=True))


def empty_frame(h=480, w=640):
    return np.full((h, w, 3), 40, dtype=np.uint8)


def frame_with_item(h=480, w=640, x=300, y=200, size=120):
    f = empty_frame(h, w)
    f[y : y + size, x : x + size] = (30, 200, 220)
    return f


def make_pipeline(frames, outputs, tmp_path, threshold=0.7, early_frames=0):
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
        ListSource(frames),
        FixedClassifier(outputs),
        CallbackSink(got.append),
        store,
        FaceGuard(False),
    )
    return pipe, got, store


@pytest.fixture
def trigger_cfg():
    return TriggerConfig(diff_threshold=25, min_changed_ratio=0.02, stable_frames=3)


@pytest.fixture
def helpers():
    return type(
        "H",
        (),
        {
            "ListSource": ListSource,
            "FixedClassifier": FixedClassifier,
            "empty": staticmethod(empty_frame),
            "item": staticmethod(frame_with_item),
            "pipeline": staticmethod(make_pipeline),
        },
    )
