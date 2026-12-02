"""Turn the Drinking Waste dataset (Dataset Ninja / Supervisely format, CC0 1.0) into
class folders of item crops that `smartbin prepare` can read.

    data/external/drinking_waste/<extracted archive>/.../ann/*.json + img/*
        |  python scripts/import_drinking_waste.py data/external/drinking_waste
        v
    data/external/drinking_waste/DrinkingWaste/<class>/<photo>/<photo>_o<k>.jpg

- Each labelled object is cut out as a square box grown by `margin` on each side - the
  same shape as the live pipeline's item crop (`ItemTrigger.item_box`).
- All crops of one photo stay in one sub-folder, so `prepare` keeps them in one split.
- Classes: aluminium can -> metal, plastic bottle / plastic milk bottle -> plastic;
  glass bottle is skipped (no glass bin).
- At most `--max-per-class` crops per class (photos sampled with a fixed seed), so this
  large set does not outweigh TrashNet and RealWaste.

Only numpy and OpenCV are used, so it can run with `python -I` on downloaded data.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

CLASS_MAP = {
    "aluminium can": "metal",
    "aluminum can": "metal",
    "plastic bottle": "plastic",
    "plastic milk bottle": "plastic",
    "other: plastic milk bottle": "plastic",
}
MIN_SIDE = 32  # px; smaller objects are too blurry to learn from


def square_box(
    left: float, top: float, right: float, bottom: float, width: int, height: int, margin: float
) -> tuple[int, int, int, int] | None:
    """Square box around the object, grown by `margin` per side, clamped to the image."""
    if right - left < MIN_SIDE or bottom - top < MIN_SIDE:
        return None
    cx, cy = (left + right) / 2, (top + bottom) / 2
    half = max(right - left, bottom - top) * (0.5 + margin)
    box = (
        max(0, int(cx - half)),
        max(0, int(cy - half)),
        min(width, int(cx + half)),
        min(height, int(cy + half)),
    )
    return box if box[2] - box[0] >= MIN_SIDE and box[3] - box[1] >= MIN_SIDE else None


def objects(ann_file: Path) -> list[tuple[str, tuple[float, float, float, float]]]:
    """(class title, (left, top, right, bottom)) of every rectangle in one annotation file."""
    ann = json.loads(ann_file.read_text(encoding="utf-8"))
    out = []
    for obj in ann.get("objects", []):
        if obj.get("geometryType") != "rectangle":
            continue
        (x0, y0), (x1, y1) = obj["points"]["exterior"][:2]
        out.append(
            (str(obj["classTitle"]).lower(), (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)))
        )
    return out


def image_for(ann_file: Path) -> Path | None:
    """Supervisely: <ds>/ann/<image name>.json  ->  <ds>/img/<image name>."""
    img = ann_file.parent.parent / "img" / ann_file.name[: -len(".json")]
    return img if img.is_file() else None


def imread(path: Path) -> np.ndarray | None:
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


def convert(
    src: Path, out: Path, margin: float = 0.15, max_per_class: int = 1500, seed: int = 0
) -> dict[str, int]:
    photos: dict[str, list[Path]] = defaultdict(list)  # class -> annotation files
    for ann_file in sorted(src.rglob("ann/*.json")):
        classes = {CLASS_MAP.get(title) for title, _ in objects(ann_file)} - {None}
        for c in classes:
            photos[str(c)].append(ann_file)

    counts: dict[str, int] = {}
    for cls in sorted(photos):
        files = photos[cls]
        random.Random(f"{seed}/{cls}").shuffle(files)
        n = 0
        for ann_file in files:
            if n >= max_per_class:
                break
            img_path = image_for(ann_file)
            img = imread(img_path) if img_path else None
            if img is None:
                continue
            h, w = img.shape[:2]
            stem = Path(ann_file.name[: -len(".json")]).stem
            for k, (title, (x0, y0, x1, y1)) in enumerate(objects(ann_file)):
                if CLASS_MAP.get(title) != cls or n >= max_per_class:
                    continue
                box = square_box(x0, y0, x1, y1, w, h, margin)
                if box is None:
                    continue
                bx0, by0, bx1, by1 = box
                target = out / cls / stem / f"{stem}_o{k}.jpg"
                target.parent.mkdir(parents=True, exist_ok=True)
                ok, buf = cv2.imencode(
                    ".jpg", img[by0:by1, bx0:bx1], [cv2.IMWRITE_JPEG_QUALITY, 95]
                )
                if ok:
                    buf.tofile(str(target))
                    n += 1
        counts[cls] = n
    return counts


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("src", type=Path, help="folder with the extracted Supervisely archive")
    p.add_argument("--out", type=Path, help="default: <src>/DrinkingWaste")
    p.add_argument("--margin", type=float, default=0.15, help="same as model.item_margin")
    p.add_argument("--max-per-class", type=int, default=1500)
    a = p.parse_args()
    out = a.out or a.src / "DrinkingWaste"
    counts = convert(a.src, out, a.margin, a.max_per_class)
    print(f"crops written to {out}: {counts}")


if __name__ == "__main__":
    main()
