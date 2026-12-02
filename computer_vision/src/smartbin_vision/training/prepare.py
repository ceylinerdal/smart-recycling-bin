"""Build one manifest CSV (path, label, split, sha1, source, group) from one or more folders.

    data/raw/own/<class>/*.jpg          our own photos from the bin
    data/external/trashnet/<class>/*.jpg public dataset (only the classes we use)

- Files are not copied; the manifest points to them (relative to the project root when
  possible, so the same CSV works on Windows and macOS).
- Exact duplicates (same SHA-1) are kept once, so the same photo can never be in both
  train and test (data leakage).
- Split is stratified per (class, source): 70 / 15 / 15, so our own photos are split in
  the same ratio even though the public dataset is much larger.
- Split unit is the *item*: all photos of one physical item always go to the same split,
  so the test set never shows an item seen in training. An item is recognised by
    a sub-folder inside the class folder   data/raw/phone/metal/pink_cup/*.jpg
    an item number in the file name        data/raw/own/metal/metal_i007_....jpg (capture)
  Files with neither (public datasets) are their own group.
- Each (class, source) gets its own seeded shuffle, so adding photos to one source never
  changes the split of another (TrashNet's test set stays the same across days).
- Folder names are matched case-insensitively; a few common aliases are mapped
  (e.g. "cardboard" -> "paper") and unknown classes are skipped with a warning.
"""

from __future__ import annotations

import csv
import hashlib
import logging
import random
from collections import defaultdict
from pathlib import Path

from ..capture import item_of
from ..config import PROJECT_ROOT

log = logging.getLogger(__name__)

EXTS = {".jpg", ".jpeg", ".png"}
ALIASES = {
    "cardboard": "paper",
    "papers": "paper",
    "plastics": "plastic",
    "metals": "metal",
    "trash": "other",
    "glass": "other",
}
RATIOS = (0.70, 0.15, 0.15)


def _sha1(path: Path) -> str:
    h = hashlib.sha1()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _portable(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def resolve(path_str: str) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else PROJECT_ROOT / p


def _item_key(img: Path, class_dir: Path) -> str:
    """Which physical item a photo shows (see module docstring)."""
    rel = img.relative_to(class_dir)
    if len(rel.parts) > 1:
        return "/".join(rel.parts[:-1])
    item = item_of(img.name)
    return img.name if item is None else f"i{item:03d}"


def prepare(
    sources: list[Path], out_csv: Path, classes: tuple[str, ...], seed: int = 42
) -> dict[str, dict[str, int]]:
    by_class: dict[str, list[tuple[Path, str, str, str]]] = defaultdict(list)
    seen: set[str] = set()
    skipped: dict[str, int] = defaultdict(int)

    for src in sources:
        for class_dir in sorted(d for d in src.iterdir() if d.is_dir()):
            name = class_dir.name.lower()
            label = ALIASES.get(name, name)
            if label not in classes:
                skipped[class_dir.name] += 1
                continue
            for img in sorted(class_dir.rglob("*")):
                if img.suffix.lower() not in EXTS:
                    continue
                digest = _sha1(img)
                if digest in seen:
                    continue
                seen.add(digest)
                by_class[label].append((img, digest, src.name, _item_key(img, class_dir)))

    if skipped:
        log.warning("skipped folders not in classes %s: %s", classes, sorted(skipped))
    missing = [c for c in classes if not by_class[c]]
    if missing:
        raise ValueError(f"no images found for classes: {missing}")

    rows, summary = [], {}
    for label in classes:
        summary[label] = {"train": 0, "val": 0, "test": 0}
        by_source: dict[str, list[tuple[Path, str, str, str]]] = defaultdict(list)
        for entry in by_class[label]:
            by_source[entry[2]].append(entry)
        for source in sorted(by_source):
            groups: dict[str, list[tuple[Path, str, str, str]]] = defaultdict(list)
            for entry in by_source[source]:
                groups[entry[3]].append(entry)
            keys = sorted(groups)
            random.Random(f"{seed}/{source}/{label}").shuffle(keys)
            n = len(keys)
            n_train, n_val = int(n * RATIOS[0]), int(n * RATIOS[1])
            splits = ["train"] * n_train + ["val"] * n_val + ["test"] * (n - n_train - n_val)
            for key, split in zip(keys, splits, strict=True):
                for img, digest, _, _ in groups[key]:
                    summary[label][split] += 1
                    rows.append(
                        {
                            "path": _portable(img),
                            "label": label,
                            "split": split,
                            "sha1": digest,
                            "source": source,
                            "group": f"{source}/{label}/{key}",
                        }
                    )
            if n < 7:
                log.warning(
                    "%s/%s has only %d item(s): val/test may be empty - collect more items",
                    source,
                    label,
                    n,
                )

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["path", "label", "split", "sha1", "source", "group"])
        writer.writeheader()
        writer.writerows(rows)

    for label, s in summary.items():
        log.info("%-8s train=%d val=%d test=%d", label, s["train"], s["val"], s["test"])
    log.info("manifest written: %s (%d images)", out_csv, len(rows))
    return summary


def read_manifest(csv_path: Path, split: str | None = None) -> list[dict[str, str]]:
    with csv_path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [r for r in rows if split is None or r["split"] == split]
