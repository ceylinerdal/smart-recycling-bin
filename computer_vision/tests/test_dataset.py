"""Own-photo dataset: item numbers from capture and leak-free splits in prepare."""

from collections import defaultdict

import numpy as np

from smartbin_vision.capture import item_of, next_item_number, photo_name
from smartbin_vision.io_utils import imwrite
from smartbin_vision.training.prepare import prepare, read_manifest

CLASSES = ("paper", "plastic", "metal")


def test_photo_name_carries_item_number():
    name = photo_name("metal", 7, 1_764_500_000.123)
    assert name.startswith("metal_i007_") and name.endswith(".jpg")
    assert item_of(name) == 7
    assert item_of("paper370.jpg") is None


def test_next_item_number_continues_after_last_session(tmp_path):
    assert next_item_number(tmp_path) == 1
    img = np.zeros((8, 8, 3), np.uint8)
    imwrite(tmp_path / "paper" / photo_name("paper", 3, 0.0), img)
    imwrite(tmp_path / "metal" / photo_name("metal", 12, 0.0), img)
    assert next_item_number(tmp_path) == 13


def _own_photos(root, items_per_class=20, photos_per_item=5):
    """Each item gets a different colour; its photos are near-copies (like real captures)."""
    rng = np.random.default_rng(0)
    item = 0
    for c in CLASSES:
        for _ in range(items_per_class):
            item += 1
            base = rng.integers(0, 255, 3)
            for k in range(photos_per_item):
                img = np.full((16, 16, 3), base, np.uint8)
                img[0, 0] = k  # makes every file unique (no SHA-1 dedupe)
                imwrite(root / c / photo_name(c, item, item * 100 + k), img)


def _public_photos(root, n=40):
    for c in CLASSES:
        for i in range(n):
            img = np.full((16, 16, 3), i, np.uint8)
            img[1, 1] = CLASSES.index(c)
            imwrite(root / c / f"{c}{i}.jpg", img)


def test_photos_of_one_item_never_cross_splits(tmp_path):
    _own_photos(tmp_path / "own")
    rows = read_manifest(_manifest(tmp_path, [tmp_path / "own"], "m.csv"))
    splits_per_item = defaultdict(set)
    for r in rows:
        splits_per_item[r["group"]].add(r["split"])
    assert len(splits_per_item) == 60
    assert all(len(s) == 1 for s in splits_per_item.values())


def test_own_source_is_split_70_15_15_per_class(tmp_path):
    _public_photos(tmp_path / "trashnet")
    _own_photos(tmp_path / "own")
    out = tmp_path / "m.csv"
    prepare([tmp_path / "trashnet", tmp_path / "own"], out, CLASSES)
    for c in CLASSES:
        own = [r for r in read_manifest(out) if r["source"] == "own" and r["label"] == c]
        items = {
            s: len({r["group"] for r in own if r["split"] == s}) for s in ("train", "val", "test")
        }
        assert items == {"train": 14, "val": 3, "test": 3}  # 20 items per class


def test_adding_own_photos_keeps_public_split(tmp_path):
    _public_photos(tmp_path / "trashnet")
    before = {
        r["path"]: r["split"]
        for r in read_manifest(_manifest(tmp_path, [tmp_path / "trashnet"], "a.csv"))
    }
    _own_photos(tmp_path / "own")
    after = {
        r["path"]: r["split"]
        for r in read_manifest(
            _manifest(tmp_path, [tmp_path / "trashnet", tmp_path / "own"], "b.csv")
        )
    }
    assert all(after[p] == s for p, s in before.items())


def _manifest(tmp_path, sources, name):
    out = tmp_path / name
    prepare(sources, out, CLASSES)
    return out


def test_item_sub_folders_are_kept_together(tmp_path):
    rng = np.random.default_rng(3)
    for c in CLASSES:
        for item in range(10):
            for k in range(4):
                img = rng.integers(0, 255, (16, 16, 3), dtype=np.uint8)
                imwrite(tmp_path / "phone" / c / f"thing_{item}" / f"IMG_{k}.jpg", img)
    rows = read_manifest(_manifest(tmp_path, [tmp_path / "phone"], "m.csv"))
    splits_per_item = defaultdict(set)
    for r in rows:
        splits_per_item[r["group"]].add(r["split"])
    assert len(rows) == 120 and len(splits_per_item) == 30
    assert all(len(s) == 1 for s in splits_per_item.values())
    assert {r["split"] for r in rows} == {"train", "val", "test"}


def test_capture_saves_the_same_item_crop_as_the_live_pipeline(trigger_cfg, helpers, tmp_path):
    """Training photos must look like what the model sees live: the item crop."""
    from smartbin_vision.capture import photo_to_save
    from smartbin_vision.config import Config, ModelConfig
    from smartbin_vision.output import CallbackSink
    from smartbin_vision.pipeline import VisionPipeline
    from smartbin_vision.privacy import FaceGuard
    from smartbin_vision.trigger import ItemTrigger

    empty, item = helpers.empty(), helpers.item()
    trigger = ItemTrigger(trigger_cfg)
    trigger.set_background(empty)
    saved, reason = photo_to_save(item, trigger, crop_to_item=True, margin=0.15)
    assert saved is not None and reason == ""
    assert saved.shape[0] < item.shape[0] and saved.shape[1] < item.shape[1]

    cfg = Config(trigger=trigger_cfg, model=ModelConfig(crop_to_item=True, item_margin=0.15))
    pipe = VisionPipeline(
        cfg,
        helpers.ListSource([]),
        helpers.FixedClassifier([(1, 0, 0)]),
        sink=CallbackSink(lambda r: None),
        face_guard=FaceGuard(enabled=False),
    )
    pipe.trigger.set_background(empty)
    assert np.array_equal(saved, pipe._focus(item))


def test_capture_refuses_a_photo_without_floor_or_item(trigger_cfg, helpers):
    from smartbin_vision.capture import photo_to_save
    from smartbin_vision.trigger import ItemTrigger

    trigger = ItemTrigger(trigger_cfg)
    image, reason = photo_to_save(helpers.item(), trigger, crop_to_item=True, margin=0.15)
    assert image is None and "press b" in reason
    trigger.set_background(helpers.empty())
    image, reason = photo_to_save(helpers.empty(), trigger, crop_to_item=True, margin=0.15)
    assert image is None and "no item" in reason


def test_capture_without_crop_to_item_saves_the_whole_chamber(trigger_cfg, helpers):
    from smartbin_vision.capture import photo_to_save
    from smartbin_vision.trigger import ItemTrigger

    chamber = helpers.item()
    image, _ = photo_to_save(chamber, ItemTrigger(trigger_cfg), crop_to_item=False, margin=0.15)
    assert image is chamber
