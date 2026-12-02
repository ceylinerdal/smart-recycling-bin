"""Turn a cropped BGR chamber image into model input.

The SAME constants are used by training (`training/data.py`) and inference, so the
model always sees images prepared the same way.
"""

from __future__ import annotations

import cv2
import numpy as np

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def to_rgb_square(img_bgr: np.ndarray, size: int) -> np.ndarray:
    """BGR (OpenCV) -> RGB, resized to size x size. Returns uint8 HWC."""
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    return cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)


def to_model_input(img_bgr: np.ndarray, size: int) -> np.ndarray:
    """Returns float32 array of shape (1, 3, size, size), ImageNet-normalised."""
    x = to_rgb_square(img_bgr, size).astype(np.float32) / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None, ...])


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)
