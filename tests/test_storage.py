"""Runtime store and image I/O: retention, purge, non-ASCII paths."""

from datetime import date, timedelta

import numpy as np

from smartbin_vision.io_utils import imread, imwrite
from smartbin_vision.storage import RuntimeStore
from smartbin_vision.types import ClassificationResult


def test_unicode_path_roundtrip(tmp_path):
    p = tmp_path / "Masaüstü" / "çöp_şişe.jpg"
    img = np.random.randint(0, 255, (32, 48, 3), dtype=np.uint8)
    imwrite(p, img)
    back = imread(p)
    assert back is not None and back.shape == img.shape


def test_retention_purges_old_folders(tmp_path):
    store = RuntimeStore(tmp_path, retention_days=30)
    today = date(2026, 12, 1)
    for d in (today, today - timedelta(days=10), today - timedelta(days=45)):
        (store.images_dir / d.isoformat()).mkdir(parents=True)
    assert store.purge_old_images(today) == 1
    assert len(list(store.images_dir.iterdir())) == 2


def test_purge_all_images_keeps_results_and_dataset(tmp_path):
    store = RuntimeStore(tmp_path / "runtime")
    dataset = tmp_path / "data" / "raw" / "own" / "paper" / "paper_i001.jpg"
    dataset.parent.mkdir(parents=True)
    dataset.write_bytes(b"x")
    result = ClassificationResult(item_id=1, label="paper", confidence=0.9, probs={"paper": 0.9})
    img = np.zeros((10, 10, 3), np.uint8)
    store.save(result, img)
    (store.images_dir / "2026-11-01").mkdir()
    (store.images_dir / "2026-11-01" / "000001_metal.jpg").write_bytes(b"x")
    assert store.purge_all_images() == 2
    assert not store.images_dir.exists()
    assert store.results_file.exists() and dataset.exists()
    assert store.purge_all_images(results=True) == 0
    assert not store.results_file.exists()
