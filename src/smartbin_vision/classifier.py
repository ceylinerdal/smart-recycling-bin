"""Classifiers. Live inference uses ONNX Runtime (no torch needed at run time).

Next to every exported model there is a metadata file:
    models/classifier.onnx
    models/classifier.json   {"classes": [...], "input_size": 224, "version": "...", ...}
so the class order can never get out of sync with the model.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from .preprocess import softmax, to_model_input

# Test-time augmentation: the same crop seen 4 ways (the model was trained with any
# rotation and flips), probabilities averaged. Measured on the test split: top-1 96.7 ->
# 97.4 %, confident wrong labels 5 -> 3, empty floors labelled 1 -> 0 of 200, ~20 ms.
TTA_VIEWS = (
    lambda x: x,
    lambda x: cv2.flip(x, 1),
    lambda x: cv2.rotate(x, cv2.ROTATE_90_CLOCKWISE),
    lambda x: cv2.rotate(x, cv2.ROTATE_90_COUNTERCLOCKWISE),
)


class Classifier(Protocol):
    classes: tuple[str, ...]
    version: str

    def predict(self, img_bgr: np.ndarray) -> dict[str, float]: ...


def metadata_path(model_path: str | Path) -> Path:
    return Path(model_path).with_suffix(".json")


class OnnxClassifier:
    def __init__(
        self,
        model_path: str | Path,
        providers: tuple[str, ...] = ("CPUExecutionProvider",),
        tta: bool = False,
    ):
        import onnxruntime as ort  # "infer" extra

        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(
                f"{model_path} not found. Train and export first: "
                "'smartbin train' then 'smartbin export'."
            )
        meta = json.loads(metadata_path(model_path).read_text(encoding="utf-8"))
        self.classes: tuple[str, ...] = tuple(meta["classes"])
        self.input_size: int = int(meta.get("input_size", 224))
        self.version: str = str(meta.get("version", model_path.stem))
        self.tta = tta

        # Unavailable providers are skipped; CPU is always kept as the last fallback.
        available = ort.get_available_providers()
        chosen = [p for p in providers if p in available]
        if "CPUExecutionProvider" not in chosen:
            chosen.append("CPUExecutionProvider")
        self._session = ort.InferenceSession(str(model_path), providers=chosen)
        self.providers: tuple[str, ...] = tuple(self._session.get_providers())
        self._input = self._session.get_inputs()[0].name

    def predict(self, img_bgr: np.ndarray) -> dict[str, float]:
        views = TTA_VIEWS if self.tta else TTA_VIEWS[:1]
        x = np.concatenate([to_model_input(v(img_bgr), self.input_size) for v in views])
        logits = np.asarray(self._session.run(None, {self._input: x})[0])
        probs = softmax(logits).mean(axis=0)
        return {c: float(p) for c, p in zip(self.classes, probs, strict=True)}


def live_label(
    probs: dict[str, float], threshold: float, class_thresholds: dict[str, float] | None = None
) -> tuple[str, bool]:
    """One line for an on-screen view, with the same rule as the live pipeline: the top class,
    or "uncertain (top)" when it is below its threshold. Returns (text, sure)."""
    top = max(probs, key=lambda k: probs[k])
    sure = probs[top] >= (class_thresholds or {}).get(top, threshold)
    head = top if sure else f"uncertain ({top})"
    scores = " ".join(f"{k} {v:.2f}" for k, v in probs.items())
    return f"{head} {probs[top]:.2f}  [{scores}]", sure


def try_load_onnx(
    model_path: str | Path,
    providers: tuple[str, ...] = ("CPUExecutionProvider",),
    tta: bool = False,
) -> OnnxClassifier | None:
    """The model for an on-screen label, or None (no model file / no onnxruntime) so that
    preview and capture still work without it."""
    try:
        return OnnxClassifier(model_path, providers, tta)
    except (FileNotFoundError, ImportError):
        return None
