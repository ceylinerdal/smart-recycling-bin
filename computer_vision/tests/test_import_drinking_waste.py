"""scripts/import_drinking_waste.py: Supervisely boxes -> square item crops per class."""

import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np

_spec = importlib.util.spec_from_file_location(
    "import_drinking_waste", Path(__file__).parents[1] / "scripts" / "import_drinking_waste.py"
)
assert _spec is not None and _spec.loader is not None
dw = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dw)


def rect(title, x0, y0, x1, y1):
    return {
        "classTitle": title,
        "geometryType": "rectangle",
        "points": {"exterior": [[x0, y0], [x1, y1]]},
    }


def make_photo(ds: Path, name: str, objs):
    (ds / "img").mkdir(parents=True, exist_ok=True)
    (ds / "ann").mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(ds / "img" / name), np.full((400, 600, 3), 120, np.uint8))
    (ds / "ann" / f"{name}.json").write_text(json.dumps({"objects": objs}))


def test_square_box_grows_and_clamps():
    assert dw.square_box(100, 100, 200, 300, 600, 400, 0.15) == (20, 70, 280, 330)
    assert dw.square_box(0, 0, 100, 100, 600, 400, 0.15) == (0, 0, 115, 115)
    assert dw.square_box(10, 10, 20, 20, 600, 400, 0.15) is None  # too small


def test_convert_maps_classes_skips_glass_and_groups_by_photo(tmp_path):
    ds = tmp_path / "src" / "drinking-waste" / "ds0"
    make_photo(
        ds,
        "a.jpg",
        [rect("aluminium can", 50, 50, 150, 200), rect("glass bottle", 300, 50, 400, 300)],
    )
    make_photo(
        ds,
        "b.jpg",
        [rect("plastic bottle", 50, 50, 150, 250), rect("plastic bottle", 300, 50, 400, 250)],
    )
    make_photo(ds, "c.jpg", [rect("plastic milk bottle", 200, 100, 320, 300)])
    out = tmp_path / "DrinkingWaste"
    counts = dw.convert(tmp_path / "src", out)
    assert counts == {"metal": 1, "plastic": 3}
    assert sorted(p.relative_to(out).as_posix() for p in out.rglob("*.jpg")) == [
        "metal/a/a_o0.jpg",
        "plastic/b/b_o0.jpg",
        "plastic/b/b_o1.jpg",
        "plastic/c/c_o0.jpg",
    ]
    crop = cv2.imread(str(out / "metal" / "a" / "a_o0.jpg"))
    assert crop is not None
    assert crop.shape[0] == crop.shape[1]  # square, like the live item crop


def test_convert_caps_each_class(tmp_path):
    ds = tmp_path / "src" / "ds0"
    for i in range(5):
        make_photo(ds, f"p{i}.jpg", [rect("plastic bottle", 50, 50, 150, 250)])
    counts = dw.convert(tmp_path / "src", tmp_path / "out", max_per_class=3)
    assert counts == {"plastic": 3}
