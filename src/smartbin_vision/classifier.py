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

import numpy as np

from .preprocess import softmax, to_model_input


class Classifier(Protocol):
    classes: tuple[str, ...]
    version: str

    def predict(self, img_bgr: np.ndarray) -> dict[str, float]: ...


def metadata_path(model_path: str | Path) -> Path:
    return Path(model_path).with_suffix(".json")


class OnnxClassifier:
    def __init__(
        self, model_path: str | Path, providers: tuple[str, ...] = ("CPUExecutionProvider",)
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

        # Unavailable providers are skipped; CPU is always kept as the last fallback.
        available = ort.get_available_providers()
        chosen = [p for p in providers if p in available]
        if "CPUExecutionProvider" not in chosen:
            chosen.append("CPUExecutionProvider")
        self._session = ort.InferenceSession(str(model_path), providers=chosen)
        self.providers: tuple[str, ...] = tuple(self._session.get_providers())
        self._input = self._session.get_inputs()[0].name

    def predict(self, img_bgr: np.ndarray) -> dict[str, float]:
        x = to_model_input(img_bgr, self.input_size)
        logits = np.asarray(self._session.run(None, {self._input: x})[0])[0]
        probs = softmax(logits)
        return {c: float(p) for c, p in zip(self.classes, probs, strict=True)}
