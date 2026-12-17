"""scripts/import_taco.py: COCO boxes -> item crops, ODbL photos and other classes skipped."""

import importlib.util
import json
import sys
from pathlib import Path

import cv2
import numpy as np

SCRIPTS = Path(__file__).parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
_spec = importlib.util.spec_from_file_location("import_taco", SCRIPTS / "import_taco.py")
assert _spec is not None and _spec.loader is not None
taco = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(taco)


def make_dataset(root: Path):
    (root / "batch_1").mkdir(parents=True)
    for name in ("a.jpg", "b.jpg", "c.jpg", "d.jpg"):
        cv2.imwrite(str(root / "batch_1" / name), np.full((400, 600, 3), 100, np.uint8))
    images = [
        {"id": 1, "file_name": "batch_1/a.jpg", "width": 600, "height": 400, "license": None},
        {
            "id": 2,
            "file_name": "batch_1/b.jpg",
            "width": 600,
            "height": 400,
            "license": "ODBL (c) OpenLitterMap & Contributors",
        },
        {"id": 3, "file_name": "batch_1/c.jpg", "width": 600, "height": 400, "license": "CC"},
        {"id": 4, "file_name": "batch_1/d.jpg", "width": 400, "height": 600, "license": None},
    ]
    categories = [
        {"id": 10, "name": "Plastic bottle cap", "supercategory": "Bottle cap"},
        {"id": 11, "name": "Drink can", "supercategory": "Can"},
        {"id": 12, "name": "Glass bottle", "supercategory": "Bottle"},
    ]
    annotations = [
        {"id": 100, "image_id": 1, "category_id": 10, "bbox": [50, 50, 60, 60]},
        {"id": 101, "image_id": 1, "category_id": 12, "bbox": [300, 50, 100, 250]},  # not taken
        {"id": 102, "image_id": 2, "category_id": 10, "bbox": [50, 50, 60, 60]},  # ODbL
        {"id": 103, "image_id": 3, "category_id": 11, "bbox": [200, 100, 80, 150]},
        {"id": 104, "image_id": 3, "category_id": 10, "bbox": [10, 10, 8, 8]},  # too small
        {"id": 105, "image_id": 4, "category_id": 11, "bbox": [50, 50, 80, 150]},  # size mismatch
    ]
    (root / "annotations.json").write_text(
        json.dumps({"images": images, "categories": categories, "annotations": annotations})
    )


def test_convert_skips_odbl_other_classes_tiny_boxes_and_rotated_photos(tmp_path):
    data = tmp_path / "data"
    make_dataset(data)
    out = tmp_path / "TACO"
    stats = taco.convert(data, out)
    assert sorted(p.relative_to(out).as_posix() for p in out.rglob("*.jpg")) == [
        "metal/batch_1_c/batch_1_c_a103.jpg",
        "plastic/batch_1_a/batch_1_a_a100.jpg",
    ]
    assert stats["skipped"] == {"odbl photo": 1, "too small": 1, "size mismatch": 1}
    crop = cv2.imread(str(out / "metal" / "batch_1_c" / "batch_1_c_a103.jpg"))
    assert crop is not None
    assert crop.shape[0] == crop.shape[1]


def test_licence_filter():
    assert taco.excluded_licence("ODBL (c) OpenLitterMap & Contributors")
    assert not taco.excluded_licence("CC")
    assert not taco.excluded_licence(None)


def test_needed_photos_lists_only_used_non_odbl_photos(tmp_path):
    data = tmp_path / "data"
    make_dataset(data)
    (data / "annotations.json").write_text(
        (data / "annotations.json").read_text().replace('"license"', '"flickr_url": "u", "license"')
    )
    assert [p.name for _, p in taco.needed_photos(data)] == ["a.jpg", "c.jpg", "d.jpg"]


def test_cartons_go_to_paper_but_paper_cups_stay_out():
    assert taco.CLASS_MAP["drink carton"] == "paper"
    assert taco.CLASS_MAP["corrugated carton"] == "paper"
    assert "paper cup" not in taco.CLASS_MAP
    assert set(taco.CLASS_MAP.values()) == {"paper", "plastic", "metal"}
