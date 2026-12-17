"""Turn TACO (Trash Annotations in Context, Zenodo v1.0, CC BY 4.0) into class folders of
item crops for `smartbin prepare` - mainly for bottle caps and lids, which no other source has.

    data/external/taco/raw/data/annotations.json + data/batch_*/*.jpg
        |  python -I scripts/import_taco.py data/external/taco/raw/data
        v
    data/external/taco/TACO/<class>/<batch>_<photo>/<batch>_<photo>_a<id>.jpg

- Licence: the dataset is CC BY 4.0 (Zenodo record 3587843), but some photos come from
  OpenLitterMap and are tagged ODbL in annotations.json. Those photos are **skipped**, so
  only CC BY 4.0 material is used (cite: Proença & Simões, TACO, arXiv:2003.06975).
- Classes: caps, lids, cans, cartons (-> paper, drink cartons included) and many kinds of
  plastic (bottles, film, bags, cups, containers, straws, styrofoam, ...) - see CLASS_MAP.
  Glass, plain paper and unclear items are not taken.
- Same square item crop as the live pipeline and the Drinking Waste import.
- A photo whose decoded size does not match annotations.json (EXIF rotation not as
  expected) is skipped, so a box can never land on the wrong pixels.

Getting the photos: either the whole Zenodo archive (2.7 GB, slow), or only the ~300 photos
this script uses: put TACO's data/annotations.json (GitHub pedropro/TACO) into
data/external/taco/raw/data/, then

    python -I scripts/import_taco.py data/external/taco/raw/data --list-urls > urls.txt
    xargs -P 8 -n 2 sh -c 'mkdir -p "$(dirname "$1")" && curl -sL --fail -o "$1" "$0"' < urls.txt
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))  # our own helper, also under -I
from import_drinking_waste import imread, square_box  # noqa: E402

CLASS_MAP = {
    # caps, lids, cans (first import)
    "plastic bottle cap": "plastic",
    "plastic lid": "plastic",
    "metal bottle cap": "metal",
    "metal lid": "metal",
    "drink can": "metal",
    "food can": "metal",
    # more kinds of plastic (second import). Crisp packets (metallised film) and paper cups
    # (plastic-lined) are left out on purpose: which bin they belong to is not clear.
    "clear plastic bottle": "plastic",
    "other plastic bottle": "plastic",
    "plastic film": "plastic",
    "other plastic wrapper": "plastic",
    "single-use carrier bag": "plastic",
    "garbage bag": "plastic",
    "polypropylene bag": "plastic",
    "other plastic": "plastic",
    "styrofoam piece": "plastic",
    "plastic straw": "plastic",
    "plastic utensils": "plastic",
    "disposable plastic cup": "plastic",
    "other plastic cup": "plastic",
    "disposable food container": "plastic",
    "foam food container": "plastic",
    "spread tub": "plastic",
    "other plastic container": "plastic",
    "tupperware": "plastic",
    "squeezable tube": "plastic",
    # cartons (third import, 17 Dec): the bin sorts every carton, drink cartons (Tetra Pak)
    # included, into paper. Paper cups stay out (plastic-lined, see above).
    "drink carton": "paper",
    "other carton": "paper",
    "corrugated carton": "paper",
    "meal carton": "paper",
    "egg carton": "paper",
    "toilet tube": "paper",
    "pizza box": "paper",
}


def excluded_licence(licence: str | None) -> bool:
    """True for photos that are not covered by CC BY 4.0 alone (ODbL / OpenLitterMap)."""
    return "odbl" in (licence or "").lower()


def needed_photos(data_dir: Path) -> list[tuple[str, Path]]:
    """(image URL, local path) of every photo `convert` will use: one of our classes and not
    ODbL. The URLs are TACO's own image server (the `flickr_url` field)."""
    ann = json.loads((data_dir / "annotations.json").read_text(encoding="utf-8"))
    cats = {c["id"]: c["name"].lower() for c in ann["categories"]}
    ids = {a["image_id"] for a in ann["annotations"] if cats.get(a["category_id"]) in CLASS_MAP}
    return [
        (i["flickr_url"], data_dir / i["file_name"])
        for i in ann["images"]
        if i["id"] in ids and not excluded_licence(i.get("license"))
    ]


def convert(data_dir: Path, out: Path, margin: float = 0.15) -> dict[str, Counter]:
    ann = json.loads((data_dir / "annotations.json").read_text(encoding="utf-8"))
    cats = {c["id"]: c["name"].lower() for c in ann["categories"]}
    images = {i["id"]: i for i in ann["images"]}
    by_image: dict[int, list[dict]] = {}
    for a in ann["annotations"]:
        if cats.get(a["category_id"]) in CLASS_MAP:
            by_image.setdefault(a["image_id"], []).append(a)

    stats: dict[str, Counter] = {"crops": Counter(), "skipped": Counter()}
    for image_id, anns in sorted(by_image.items()):
        info = images[image_id]
        if excluded_licence(info.get("license")):
            stats["skipped"]["odbl photo"] += 1
            continue
        img = imread(data_dir / info["file_name"])
        if img is None:
            stats["skipped"]["unreadable"] += 1
            continue
        h, w = img.shape[:2]
        if (w, h) != (info["width"], info["height"]):
            stats["skipped"]["size mismatch"] += 1
            continue
        stem = Path(info["file_name"]).with_suffix("").as_posix().replace("/", "_")
        for a in anns:
            cls = CLASS_MAP[cats[a["category_id"]]]
            x, y, bw, bh = a["bbox"]
            box = square_box(x, y, x + bw, y + bh, w, h, margin)
            if box is None:
                stats["skipped"]["too small"] += 1
                continue
            x0, y0, x1, y1 = box
            target = out / cls / stem / f"{stem}_a{a['id']}.jpg"
            target.parent.mkdir(parents=True, exist_ok=True)
            ok, buf = cv2.imencode(".jpg", img[y0:y1, x0:x1], [cv2.IMWRITE_JPEG_QUALITY, 95])
            if ok:
                buf.tofile(str(target))
                stats["crops"][f"{cls} ({cats[a['category_id']]})"] += 1
    return stats


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("data_dir", type=Path, help="TACO data folder with annotations.json")
    p.add_argument("--out", type=Path)
    p.add_argument("--margin", type=float, default=0.15, help="same as model.item_margin")
    p.add_argument("--list-urls", action="store_true", help="print 'URL path' of needed photos")
    a = p.parse_args()
    if a.list_urls:
        for url, path in needed_photos(a.data_dir):
            print(url, path)
        return
    if a.out is None:
        p.error("--out is required")
    stats = convert(a.data_dir, a.out, a.margin)
    print("crops:", dict(stats["crops"]))
    print("skipped:", dict(stats["skipped"]))


if __name__ == "__main__":
    main()
