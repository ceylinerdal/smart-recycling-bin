"""`smartbin classify`: still photos, class folders, items with mistakes."""

import cv2
import numpy as np


def test_classify_paths_labels_photos_and_checks_class_folder(tmp_path):
    from smartbin_vision.batch import classify_paths

    class Always:
        def predict(self, img):
            return {"paper": 0.1, "plastic": 0.1, "metal": 0.8}

    for cls in ("metal", "paper"):
        folder = tmp_path / cls / "item1"
        folder.mkdir(parents=True)
        cv2.imwrite(str(folder / "a.jpg"), np.zeros((20, 20, 3), np.uint8))
    rows = classify_paths([tmp_path], Always(), ("paper", "plastic", "metal"))
    assert {(r["truth"], r["label"]) for r in rows} == {("metal", "metal"), ("paper", "metal")}


def test_classify_reports_items_with_mistakes(tmp_path):
    from smartbin_vision.batch import classify_paths, item_mistakes

    class ByBrightness:
        """Bright photos -> paper, dark ones -> metal."""

        def predict(self, img):
            p = 0.9 if img.mean() > 100 else 0.05
            return {"paper": p, "plastic": 0.05, "metal": 0.95 - p}

    def save(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), np.full((20, 20, 3), value, np.uint8))

    own = tmp_path / "own"
    save(own / "metal" / "metal_i001_20261202_100000_001.jpg", 200)  # wrong
    save(own / "metal" / "metal_i001_20261202_100001_002.jpg", 10)
    save(own / "metal" / "metal_i002_20261202_100002_003.jpg", 10)
    save(own / "paper" / "paper_i003_20261202_100003_004.jpg", 200)
    phone = tmp_path / "phone"
    save(phone / "metal" / "blue_can" / "IMG_1.jpg", 200)  # wrong
    save(phone / "metal" / "blue_can" / "IMG_2.jpg", 200)  # wrong
    save(phone / "metal" / "loose.jpg", 10)  # no item

    rows = classify_paths([tmp_path], ByBrightness(), ("paper", "plastic", "metal"))
    assert {r["item"] for r in rows} == {"i001", "i002", "i003", "blue_can", None}
    assert item_mistakes(rows) == [
        {"truth": "metal", "item": "blue_can", "photos": 2, "wrong": 2, "as": "paper"},
        {"truth": "metal", "item": "i001", "photos": 2, "wrong": 1, "as": "paper"},
    ]


def test_classify_command_uses_the_per_class_threshold(tmp_path, monkeypatch, capsys, helpers):
    from smartbin_vision import classifier, cli
    from smartbin_vision.io_utils import imwrite

    # plastic 0.75: above the global 0.70, below plastic's own 0.85 -> uncertain, as live
    fake = helpers.FixedClassifier([(0.15, 0.75, 0.10)])
    monkeypatch.setattr(classifier, "OnnxClassifier", lambda *a, **k: fake)
    imwrite(tmp_path / "photo.jpg", helpers.item())
    config = tmp_path / "c.yaml"
    config.write_text("model: {confidence_threshold: 0.70, class_thresholds: {plastic: 0.85}}\n")
    assert cli.main(["--config", str(config), "classify", str(tmp_path / "photo.jpg")]) == 0
    assert "uncertain (plastic)" in capsys.readouterr().out
