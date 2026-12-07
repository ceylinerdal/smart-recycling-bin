"""The full live flow, wired from the parts.

frame -> face guard -> ROI crop -> trigger -> classify (+ retakes) -> result -> store + sink

Typical use from the backend (same process):

    from smartbin_vision import build_pipeline, CallbackSink
    pipe = build_pipeline(sink=CallbackSink(handle_result))
    pipe.run()
"""

from __future__ import annotations

import logging
import time

import numpy as np

from .camera import FrameSource
from .classifier import Classifier
from .config import Config
from .output import ResultSink
from .privacy import FaceGuard, crop_roi
from .storage import RuntimeStore
from .trigger import ItemTrigger
from .types import UNCERTAIN, ClassificationResult

log = logging.getLogger(__name__)


class VisionPipeline:
    def __init__(
        self,
        cfg: Config,
        source: FrameSource,
        classifier: Classifier,
        sink: ResultSink,
        store: RuntimeStore | None = None,
        face_guard: FaceGuard | None = None,
    ):
        self.cfg = cfg
        self.source = source
        self.classifier = classifier
        self.sink = sink
        self.store = store
        self.guard = face_guard or FaceGuard.from_config(cfg)
        self.trigger = ItemTrigger(cfg.trigger)
        self._next_id = store.next_item_id() if store else 1
        self.last_frame: np.ndarray | None = None  # for an on-screen view (run --show)
        self.last_result: ClassificationResult | None = None
        self.face_blocked = False
        self.too_dark = False
        self.last_box: tuple[int, int, int, int] | None = None  # item box in the chamber
        self._early: list[tuple[np.ndarray, dict[str, float]]] = []  # recent early looks

    def _safe_chamber(self) -> np.ndarray | None:
        """Read one frame and return the cropped chamber, or None (no frame). An empty array
        means "skip this frame": a face reaches the ROI, or the chamber is too dark to judge
        (LED off, lid closed) - a dark view is not an item and must not become "paper"."""
        frame = self.source.read()
        if frame is None:
            return None
        self.last_frame = frame
        self.face_blocked = self.guard.contains_face(frame)
        if self.face_blocked:
            return np.empty(0)  # signal: frame dropped for privacy, keep running
        chamber = crop_roi(frame, self.cfg.roi)
        dark = float(chamber.mean()) < self.cfg.trigger.min_brightness
        if dark and not self.too_dark:
            log.warning("chamber too dark to classify - check the LED / lid (frames skipped)")
        elif self.too_dark and not dark:
            log.info("chamber light is back")
        self.too_dark = dark
        return np.empty(0) if dark else chamber

    def _focus(self, chamber: np.ndarray) -> np.ndarray:
        """The item itself (crop around what differs from the empty floor), or the chamber."""
        self.last_box = None
        if self.cfg.model.crop_to_item:
            self.last_box = self.trigger.item_box(chamber, self.cfg.model.item_margin)
        if self.last_box is None:
            return chamber
        x0, y0, x1, y1 = self.last_box
        return chamber[y0:y1, x0:x1]

    def _threshold(self, probs: dict[str, float]) -> float:
        """Confidence the top class needs (per-class override, else the global one)."""
        top = max(probs, key=lambda k: probs[k])
        return self.cfg.model.class_thresholds.get(top, self.cfg.model.confidence_threshold)

    def _sure(self, probs: dict[str, float]) -> bool:
        return max(probs.values()) >= self._threshold(probs)

    def classify_item(self, first: np.ndarray, t0: float) -> ClassificationResult:
        first = self._focus(first)
        best_img, best = first, self.classifier.predict(first)
        retakes = 0
        while not self._sure(best) and retakes < self.cfg.model.max_retakes:
            img = self._safe_chamber()
            if img is None or img.size == 0:
                break
            retakes += 1
            img = self._focus(img)
            probs = self.classifier.predict(img)
            if max(probs.values()) > max(best.values()):
                best_img, best = img, probs

        return self._result(best, best_img, retakes, t0)

    def _early_decision(self, chamber: np.ndarray) -> ClassificationResult | None:
        """Look at the item while it is still settling; decide now if the last `early_frames`
        looks agree with a margin above the threshold (see default.yaml), else None."""
        t0 = time.perf_counter()
        img = self._focus(chamber)
        self._early = [*self._early, (img, self.classifier.predict(img))]
        self._early = self._early[-self.cfg.model.early_frames :]
        if len(self._early) < self.cfg.model.early_frames:
            return None
        tops = {max(p, key=lambda k: p[k]) for _, p in self._early}
        margin = self.cfg.model.early_margin
        if len(tops) != 1 or not all(
            max(p.values()) >= self._threshold(p) + margin for _, p in self._early
        ):
            return None
        probs = {k: sum(p[k] for _, p in self._early) / len(self._early) for k in self._early[0][1]}
        best_img = max(self._early, key=lambda e: max(e[1].values()))[0]
        self._early = []
        self.trigger.capture_now(chamber)
        return self._result(probs, best_img, 0, t0)

    def _result(
        self, best: dict[str, float], best_img: np.ndarray, retakes: int, t0: float
    ) -> ClassificationResult:
        label = max(best, key=lambda k: best[k])
        conf = best[label]
        thr = self._threshold(best)
        result = ClassificationResult(
            item_id=self._next_id,
            label=label if conf >= thr else UNCERTAIN,
            confidence=round(conf, 4),
            probs={k: round(v, 4) for k, v in best.items()},
            retakes=retakes,
            latency_ms=round((time.perf_counter() - t0) * 1000, 1),
            model_version=self.classifier.version,
        )
        self._next_id += 1
        if self.store:
            self.store.save(result, best_img)
        return result

    def step(self) -> ClassificationResult | None | bool:
        """Process one frame. Returns a result, None (nothing yet) or False (source ended)."""
        chamber = self._safe_chamber()
        if chamber is None:
            return False
        if chamber.size == 0:
            self._early = []  # a skipped frame (face / dark) breaks "frames in a row"
            return None
        result = None
        if self.trigger.update(chamber):
            self._early = []
            result = self.classify_item(chamber, time.perf_counter())
        elif self.cfg.model.early_frames > 0 and self.trigger.early_ok:
            result = self._early_decision(chamber)
        else:
            self._early = []
        if result is not None:
            log.info("item %d -> %s (%.2f)", result.item_id, result.label, result.confidence)
            self.last_result = result
            self.sink.send(result)
            return result
        return None

    def run(self, max_items: int | None = None) -> int:
        if self.store:
            self.store.purge_old_images()
        done = 0
        while True:
            out = self.step()
            if out is False:
                break
            if isinstance(out, ClassificationResult):
                done += 1
                if max_items is not None and done >= max_items:
                    break
        return done


def build_pipeline(
    sink: ResultSink,
    source: FrameSource | None = None,
    cfg: Config | None = None,
    classifier: Classifier | None = None,
) -> VisionPipeline:
    """Default wiring: real webcam + ONNX model + runtime store from config."""
    from .camera import OpenCVCamera
    from .classifier import OnnxClassifier
    from .config import PROJECT_ROOT, load_config

    cfg = cfg or load_config()
    if source is None:
        source = OpenCVCamera(cfg.camera).open()
    if classifier is None:
        classifier = OnnxClassifier(
            PROJECT_ROOT / cfg.model.path, cfg.model.providers, cfg.model.tta
        )
    store = RuntimeStore(cfg.runtime_dir, cfg.privacy.store_images, cfg.privacy.retention_days)
    return VisionPipeline(cfg, source, classifier, sink, store)
