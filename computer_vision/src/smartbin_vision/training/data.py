"""PyTorch dataset that reads the manifest and prepares images exactly like inference.

Images are loaded with the same OpenCV path as the live camera (BGR -> RGB, square resize,
ImageNet normalisation), so there is no train/run mismatch.
"""

from __future__ import annotations

import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision.transforms import v2 as T

from ..io_utils import imread
from ..preprocess import IMAGENET_MEAN, IMAGENET_STD, to_rgb_square
from .prepare import read_manifest, resolve

AUGMENTATIONS = ("basic", "strong", "background", "hands")


def random_background(h: int, w: int, rng: random.Random) -> np.ndarray:
    """A plain surface like a bin floor, wall or table: mostly neutral tones, sometimes
    coloured, with a light gradient, sensor noise and blur. RGB uint8."""
    if rng.random() < 0.7:
        level = rng.uniform(25, 245)
        base = np.array([level + rng.uniform(-15, 15) for _ in range(3)])
    else:
        base = np.array([rng.uniform(0, 255) for _ in range(3)])
    bg = np.ones((h, w, 3), np.float32) * base
    if rng.random() < 0.5:
        horizontal = rng.random() < 0.5  # light falls off from one side
        ramp = np.linspace(rng.uniform(0.75, 1.0), rng.uniform(1.0, 1.2), w if horizontal else h)
        bg *= ramp[None, :, None] if horizontal else ramp[:, None, None]
    sigma = rng.uniform(0, 12)
    if sigma > 0:
        bg += np.random.default_rng(rng.randrange(2**31)).normal(0, sigma, bg.shape)
    bg = np.clip(bg, 0, 255).astype(np.uint8)
    if rng.random() < 0.3:
        bg = cv2.GaussianBlur(bg, (0, 0), rng.uniform(1, 4))
    return bg


class PlaceOnBackground:
    """Shrink the photo and put it on a random surface, so the model learns that the
    surface around an item does not decide the class (the live model called a plain wall
    "paper" and missed small metal items on light backgrounds). With `clutter` images the
    surface is sometimes a busy scene instead of a plain one (a room behind the item)."""

    def __init__(
        self,
        p: float = 0.5,
        scale: tuple[float, float] = (0.35, 0.9),
        seed: int = 0,
        clutter: list[Path] | None = None,
        p_clutter: float = 0.5,
    ):
        self.p, self.scale = p, scale
        self.rng = random.Random(seed)
        self.clutter = clutter or []
        self.p_clutter = p_clutter

    def _surface(self, h: int, w: int) -> np.ndarray:
        if self.clutter and self.rng.random() < self.p_clutter:
            img = imread(self.rng.choice(self.clutter))
            if img is not None:
                return cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), (w, h))
        return random_background(h, w, self.rng)

    def __call__(self, img: np.ndarray) -> np.ndarray:
        if self.rng.random() >= self.p:
            return img
        h, w = img.shape[:2]
        out = self._surface(h, w)
        s = self.rng.uniform(*self.scale)
        nh, nw = max(1, int(h * s)), max(1, int(w * s))
        small = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
        y, x = self.rng.randint(0, h - nh), self.rng.randint(0, w - nw)
        out[y : y + nh, x : x + nw] = small
        return out


class HandOcclusion:
    """Draw 2-4 shaded, skin-coloured fingers reaching in from one edge. The label stays the
    item's label, so the model learns that a hand holding an item says nothing about the
    item (live tests: a hand filling the view was classified "paper" with 0.98).
    Synthetic shapes only - no photos of real people are used."""

    def __init__(self, p: float = 0.4, seed: int = 0):
        self.p = p
        self.rng = random.Random(seed)

    def _skin(self) -> np.ndarray:
        """A random skin tone, light to dark (OpenCV HSV: hue 4-16 of 180)."""
        hue, sat, val = (
            self.rng.uniform(4, 16),
            self.rng.uniform(50, 150),
            self.rng.uniform(70, 235),
        )
        hsv = np.array([[[hue, sat, val]]], dtype=np.uint8)
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)[0, 0].astype(np.float32)

    def __call__(self, img: np.ndarray) -> np.ndarray:
        if self.rng.random() >= self.p:
            return img
        h, w = img.shape[:2]
        size = min(h, w)
        mask = np.zeros((h, w), np.uint8)
        side = self.rng.choice(["left", "right", "top", "bottom"])
        n = self.rng.randint(2, 4)
        width = int(size * self.rng.uniform(0.06, 0.10))
        length = size * self.rng.uniform(0.25, 0.6)
        angle = np.deg2rad(self.rng.uniform(-25, 25))
        along = self.rng.uniform(0.2, 0.8) * size
        for i in range(n):
            off = along + (i - n / 2) * width * 1.4
            ln = length * self.rng.uniform(0.75, 1.0)
            if side in ("left", "right"):
                x0 = -width if side == "left" else w + width
                dx = (1 if side == "left" else -1) * np.cos(angle) * ln
                p0, p1 = (x0, off), (x0 + dx, off + np.sin(angle) * ln)
            else:
                y0 = -width if side == "top" else h + width
                dy = (1 if side == "top" else -1) * np.cos(angle) * ln
                p0, p1 = (off, y0), (off + np.sin(angle) * ln, y0 + dy)
            cv2.line(
                mask,
                (int(p0[0]), int(p0[1])),
                (int(p1[0]), int(p1[1])),
                255,
                width,
                cv2.LINE_AA,
            )
        # rounded, shaded fingers: brighter in the middle, darker at the edges
        dist = cv2.distanceTransform((mask > 0).astype(np.uint8), cv2.DIST_L2, 5)
        shade = 0.7 + 0.3 * np.clip(dist / max(1.0, width / 2), 0, 1)
        hand = self._skin()[None, None, :] * shade[..., None]
        hand += np.random.default_rng(self.rng.randrange(2**31)).normal(0, 4, hand.shape)
        alpha = cv2.GaussianBlur(mask.astype(np.float32) / 255, (0, 0), 1.2)[..., None]
        out = img.astype(np.float32) * (1 - alpha) + np.clip(hand, 0, 255) * alpha
        return out.astype(np.uint8)


def build_transforms(
    train: bool,
    augment: str = "hands",
    size: int = 224,
    clutter: list[Path] | None = None,
) -> T.Compose:
    """basic: flips, small rotation, mild light change.
    strong: basic + item position/size (random crop), camera tilt (perspective), any
    rotation, focus/motion blur, larger light change, part of the item hidden by a hand
    (random erasing). Meant to close the gap between public photos and our bin camera.
    background: strong + half of the photos shrunk onto a random plain surface.
    hands: background (plain or busy `clutter` surfaces) + synthetic fingers over the item.
    """
    if augment not in AUGMENTATIONS:
        raise ValueError(f"augment must be one of {AUGMENTATIONS}, got '{augment}'")
    steps: list = [T.ToImage(), T.ToDtype(torch.float32, scale=True)]
    if train and augment == "basic":
        steps = [
            T.ToImage(),
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(),
            T.RandomRotation(degrees=(-15.0, 15.0)),
            T.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2, hue=0.02),
            T.ToDtype(torch.float32, scale=True),
        ]
    elif train:
        steps = [
            *([PlaceOnBackground()] if augment == "background" else []),
            *([PlaceOnBackground(clutter=clutter), HandOcclusion()] if augment == "hands" else []),
            T.ToImage(),
            T.RandomResizedCrop(size, scale=(0.55, 1.0), ratio=(0.8, 1.25), antialias=True),
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(),
            T.RandomRotation(degrees=(-180.0, 180.0)),
            T.RandomPerspective(distortion_scale=0.25, p=0.4),
            T.RandomApply([T.GaussianBlur(kernel_size=7, sigma=(0.3, 2.5))], p=0.3),
            T.ColorJitter(brightness=0.45, contrast=0.4, saturation=0.3, hue=0.03),
            T.ToDtype(torch.float32, scale=True),
        ]
    steps.append(T.Normalize(mean=IMAGENET_MEAN.tolist(), std=IMAGENET_STD.tolist()))
    if train and augment in ("strong", "background", "hands"):
        steps.append(T.RandomErasing(p=0.25, scale=(0.02, 0.12), value=0))
    return T.Compose(steps)


class ManifestDataset(Dataset):
    def __init__(
        self,
        manifest: Path,
        split: str,
        classes: tuple[str, ...],
        input_size: int,
        train: bool,
        source: str | None = None,
        augment: str = "hands",
        clutter: list[Path] | None = None,
    ):
        self.rows = [
            r for r in read_manifest(manifest, split) if source is None or r["source"] == source
        ]
        if not self.rows:
            where = f"split '{split}'" + (f", source '{source}'" if source else "")
            raise ValueError(f"{where} is empty in {manifest}")
        self.class_to_idx = {c: i for i, c in enumerate(classes)}
        self.input_size = input_size
        self.tf = build_transforms(train, augment, input_size, clutter)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int):
        row = self.rows[i]
        img = imread(resolve(row["path"]))
        if img is None:
            raise OSError(f"cannot read {row['path']}")
        rgb = to_rgb_square(img, self.input_size)
        return self.tf(rgb), self.class_to_idx[row["label"]]

    def labels(self) -> np.ndarray:
        return np.array([self.class_to_idx[r["label"]] for r in self.rows])
