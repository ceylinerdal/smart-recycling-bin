"""Entry point for the rest of the Smart Recycling Bin (e.g. the backend).

From the team repository root (this repository is the `computer_vision/` folder there):

    from computer_vision.classifier import classify

    result = classify(chamber_bgr)   # or classify("photo.jpg")
    # {"label": "plastic", "confidence": 0.91,
    #  "scores": {"paper": 0.06, "plastic": 0.91, "metal": 0.03}}

This is a thin wrapper: it only calls the existing ONNX classifier
(`smartbin_vision.classifier.OnnxClassifier`) - same model, same preprocessing.
It returns the raw model output: no confidence threshold, no "uncertain", no retakes.
The decision is made by the backend.

Input: an image of the inside of the bin chamber (the ROI crop), not a full camera frame
with people in it (KVKK). The full live flow with trigger, face guard and ROI crop is
`smartbin_vision.build_pipeline` / `smartbin run` (see README).

The model is loaded once, on the first call. Paths are resolved from this file's location,
so it works from any working directory.
"""

from __future__ import annotations

import os
import sys
import threading
from pathlib import Path
from typing import Any

import numpy as np

VISION_DIR = Path(__file__).resolve().parent
_SRC = VISION_DIR / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))  # use the package without `pip install -e`
# smartbin_vision finds models/, configs/ and runtime/ from SMARTBIN_HOME (else from the
# working directory). Point it at this folder so build_pipeline (contract option A) also
# works when the backend runs from the team repo root. An explicit setting wins.
os.environ.setdefault("SMARTBIN_HOME", str(VISION_DIR))

from smartbin_vision.classifier import OnnxClassifier, metadata_path  # noqa: E402
from smartbin_vision.config import load_config  # noqa: E402
from smartbin_vision.io_utils import imread  # noqa: E402

__all__ = ["VisionClassifier", "classify"]


class VisionClassifier:
    """Loads the model on first use and keeps it. Safe to share between threads."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        providers: tuple[str, ...] | None = None,
    ):
        cfg = load_config(VISION_DIR / "configs" / "local.yaml")
        path = Path(model_path) if model_path is not None else Path(cfg.model.path)
        self.model_path = path if path.is_absolute() else VISION_DIR / path
        self.providers = providers if providers is not None else cfg.model.providers
        self.tta = cfg.model.tta
        self._model: OnnxClassifier | None = None
        self._lock = threading.Lock()

    def _load(self) -> OnnxClassifier:
        with self._lock:
            if self._model is None:
                for f in (self.model_path, metadata_path(self.model_path)):
                    if not f.is_file():
                        raise FileNotFoundError(
                            f"Model file not found: {f}\n"
                            "Put classifier.onnx and classifier.json (team Drive) into "
                            f"{self.model_path.parent}, or train and export one: "
                            "'smartbin train' then 'smartbin export'."
                        )
                self._model = OnnxClassifier(self.model_path, self.providers, self.tta)
            return self._model

    @property
    def model_version(self) -> str:
        return self._load().version

    @property
    def classes(self) -> tuple[str, ...]:
        return self._load().classes

    def classify(self, image: np.ndarray | str | Path) -> dict[str, Any]:
        """Classify one image of the bin chamber.

        image: OpenCV BGR array (H x W x 3, uint8), or the path of an image file.
               If you have an RGB image (e.g. from PIL), convert it first:
               cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR).
        returns: {"label": str, "confidence": float, "scores": {label: float}}
                 label is the class with the highest score; scores sum to 1.
        """
        if isinstance(image, (str, Path)):
            loaded = imread(image)
            if loaded is None:
                raise ValueError(f"Could not read image file: {image}")
            image = loaded
        if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3:
            shape = getattr(image, "shape", type(image).__name__)
            raise ValueError(f"Expected a BGR image of shape (H, W, 3), got {shape}")
        if image.dtype != np.uint8:
            raise ValueError(f"Expected a uint8 image, got {image.dtype}")
        if image.shape[0] == 0 or image.shape[1] == 0:
            raise ValueError("Image is empty")

        scores = self._load().predict(image)
        label = max(scores, key=lambda c: scores[c])
        return {"label": label, "confidence": scores[label], "scores": scores}


_default: VisionClassifier | None = None
_default_lock = threading.Lock()


def classify(image: np.ndarray | str | Path) -> dict[str, Any]:
    """Classify one chamber image with the default model (loaded once).

    See `VisionClassifier.classify` for the input and output format.
    """
    global _default
    with _default_lock:
        if _default is None:
            _default = VisionClassifier()
    return _default.classify(image)
