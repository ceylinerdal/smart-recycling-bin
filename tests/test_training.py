"""Smoke test of prepare -> train -> export -> ONNX classifier (skipped without torch)."""

import json
import shutil

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
pytest.importorskip("onnxruntime")

import cv2  # noqa: E402

from smartbin_vision.capture import photo_name  # noqa: E402
from smartbin_vision.classifier import OnnxClassifier  # noqa: E402
from smartbin_vision.io_utils import imwrite  # noqa: E402
from smartbin_vision.training.evaluate import evaluate  # noqa: E402
from smartbin_vision.training.export import export_onnx  # noqa: E402
from smartbin_vision.training.prepare import prepare, read_manifest  # noqa: E402
from smartbin_vision.training.train import TrainArgs, train  # noqa: E402

CLASSES = ("paper", "plastic", "metal")


def _make_dataset(root, n=12):
    rng = np.random.default_rng(0)
    for c, color in zip(CLASSES, [(220, 220, 210), (30, 200, 230), (150, 150, 160)], strict=True):
        for i in range(n):
            img = np.full((96, 128, 3), 40, np.uint8)
            cv2.circle(img, tuple(int(v) for v in rng.integers(30, 70, 2)), 25, color, -1)
            imwrite(root / c / f"{i}.jpg", img)
    shutil.copy(root / "paper" / "0.jpg", root / "paper" / "dup.jpg")  # exact duplicate


def test_prepare_dedupes_and_splits(tmp_path):
    _make_dataset(tmp_path / "raw")
    out = tmp_path / "splits.csv"
    summary = prepare([tmp_path / "raw"], out, CLASSES)
    rows = read_manifest(out)
    assert len(rows) == 36  # duplicate removed
    assert all(sum(s.values()) == 12 for s in summary.values())
    assert {r["split"] for r in rows} == {"train", "val", "test"}


def _make_own(root, items=10):
    rng = np.random.default_rng(1)
    for c, color in zip(CLASSES, [(220, 220, 210), (30, 200, 230), (150, 150, 160)], strict=True):
        for it in range(items):
            for k in range(2):
                img = np.full((96, 128, 3), 60, np.uint8)
                cv2.circle(img, tuple(int(v) for v in rng.integers(30, 70, 2)), 25, color, -1)
                imwrite(root / c / photo_name(c, CLASSES.index(c) * 100 + it, it * 10 + k), img)


def test_train_export_and_onnx_inference(tmp_path):
    _make_dataset(tmp_path / "raw")
    _make_own(tmp_path / "own")
    manifest = tmp_path / "splits.csv"
    prepare([tmp_path / "raw", tmp_path / "own"], manifest, CLASSES)
    ckpt = train(
        TrainArgs(
            manifest=manifest,
            out_dir=tmp_path / "models",
            epochs=2,
            warmup_epochs=1,
            batch_size=8,
            arch="mobilenet_v3_small",
            pretrained=False,
            input_size=64,
        )
    )
    report = evaluate(ckpt, manifest, tmp_path / "eval")
    assert set(report["by_source"]) == {"raw", "own"}
    own = evaluate(ckpt, manifest, tmp_path / "eval_own", source="own")
    assert own["n_images"] == report["by_source"]["own"]["n_images"] > 0
    assert (tmp_path / "eval_own" / "confusion_matrix.png").exists()
    onnx_path = export_onnx(ckpt, tmp_path / "models" / "classifier.onnx", manifest=manifest)
    meta = json.loads((tmp_path / "models" / "classifier.json").read_text(encoding="utf-8"))
    assert meta["parity"]["agree"] == meta["parity"]["n_images"] > 0
    assert meta["parity"]["max_prob_diff"] < 1e-3
    from smartbin_vision.classifier import model_files_problem

    assert model_files_problem(onnx_path) is None  # export stores the hash of the .onnx it wrote
    clf = OnnxClassifier(onnx_path)
    assert clf.providers[-1] == "CPUExecutionProvider"
    probs = clf.predict(np.zeros((96, 128, 3), np.uint8))
    assert set(probs) == set(CLASSES)
    assert abs(sum(probs.values()) - 1) < 1e-4


@pytest.mark.parametrize("augment", ["basic", "strong", "background", "hands"])
def test_train_transforms_keep_shape(augment):
    from smartbin_vision.training.data import build_transforms

    tf = build_transforms(train=True, augment=augment, size=64)
    x = tf(np.zeros((64, 64, 3), np.uint8))
    assert tuple(x.shape) == (3, 64, 64)


def test_unknown_augment_is_rejected():
    from smartbin_vision.training.data import build_transforms

    with pytest.raises(ValueError):
        build_transforms(train=True, augment="extreme")


def test_place_on_background_keeps_size_and_changes_surroundings():
    from smartbin_vision.training.data import PlaceOnBackground

    img = np.full((64, 64, 3), 200, np.uint8)
    out = PlaceOnBackground(p=1.0, scale=(0.5, 0.5), seed=1)(img)
    assert out.shape == img.shape and out.dtype == np.uint8
    assert int((out == 200).all(axis=2).sum()) == 32 * 32  # item is a quarter of the image


def test_hand_occlusion_adds_skin_coloured_fingers():
    from smartbin_vision.training.data import HandOcclusion

    img = np.full((96, 96, 3), (40, 90, 200), np.uint8)  # blue item
    out = HandOcclusion(p=1.0, seed=2)(img)
    assert out.shape == img.shape and out.dtype == np.uint8
    changed = (np.abs(out.astype(int) - img.astype(int)).sum(axis=2) > 60).mean()
    assert 0.05 < changed < 0.7  # fingers cover part of the item, not all of it
    red_over_blue = out[..., 0].astype(int) > out[..., 2].astype(int)
    assert red_over_blue.mean() > 0.05  # skin tones are red-ish


def test_place_on_background_uses_clutter_images(tmp_path):
    from smartbin_vision.training.data import PlaceOnBackground

    scene = np.zeros((40, 40, 3), np.uint8)
    scene[:, :, 1] = 255  # pure green "room"
    cv2.imwrite(str(tmp_path / "room.jpg"), scene)
    out = PlaceOnBackground(
        p=1.0, scale=(0.5, 0.5), clutter=[tmp_path / "room.jpg"], p_clutter=1.0
    )(np.full((64, 64, 3), 200, np.uint8))
    assert (out[0, 0, 1] > 200) and out[0, 0, 0] < 50  # background came from the clutter image
