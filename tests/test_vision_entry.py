"""The `classify()` entry point (repository root classifier.py) used by the backend."""

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from smartbin_vision.io_utils import imwrite

ROOT = Path(__file__).resolve().parents[1]


def load_entry():
    spec = importlib.util.spec_from_file_location("vision_entry", ROOT / "classifier.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def entry(tmp_path, monkeypatch, helpers):
    """Entry module whose ONNX classifier is replaced by a fixed fake (no model file needed)."""
    module = load_entry()
    loads = []

    def fake_onnx(path, providers, tta=False):
        loads.append(path)
        return helpers.FixedClassifier([(0.06, 0.91, 0.03)])

    monkeypatch.setattr(module, "OnnxClassifier", fake_onnx)
    (tmp_path / "classifier.onnx").write_bytes(b"")
    (tmp_path / "classifier.json").write_text("{}")
    return module, tmp_path / "classifier.onnx", loads


def chamber():
    return np.full((120, 160, 3), 128, dtype=np.uint8)


def test_classify_returns_label_confidence_scores(entry):
    module, model, _ = entry
    result = module.VisionClassifier(model).classify(chamber())
    assert result == {
        "label": "plastic",
        "confidence": 0.91,
        "scores": {"paper": 0.06, "plastic": 0.91, "metal": 0.03},
    }


def test_model_is_loaded_once(entry):
    module, model, loads = entry
    clf = module.VisionClassifier(model)
    for _ in range(3):
        clf.classify(chamber())
    assert len(loads) == 1


def test_classify_accepts_an_image_path(entry, tmp_path):
    module, model, _ = entry
    path = tmp_path / "Masaüstü" / "şişe.jpg"
    imwrite(path, chamber())
    assert module.VisionClassifier(model).classify(path)["label"] == "plastic"


@pytest.mark.parametrize(
    "bad",
    [
        np.zeros((10, 10), dtype=np.uint8),
        np.zeros((10, 10, 4), dtype=np.uint8),
        np.zeros((10, 10, 3), dtype=np.float32),
        np.zeros((0, 10, 3), dtype=np.uint8),
        [[1, 2, 3]],
    ],
)
def test_classify_rejects_wrong_input(entry, bad):
    module, model, _ = entry
    with pytest.raises(ValueError):
        module.VisionClassifier(model).classify(bad)


def test_unreadable_image_file_is_a_clear_error(entry, tmp_path):
    module, model, _ = entry
    with pytest.raises(ValueError, match="Could not read image"):
        module.VisionClassifier(model).classify(tmp_path / "missing.jpg")


def test_missing_model_is_a_clear_error(tmp_path):
    module = load_entry()
    clf = module.VisionClassifier(tmp_path / "classifier.onnx")
    with pytest.raises(FileNotFoundError, match="Model file not found"):
        clf.classify(chamber())


def test_relative_model_path_is_resolved_from_the_vision_folder():
    module = load_entry()
    clf = module.VisionClassifier("models/classifier.onnx")
    assert clf.model_path == ROOT / "models" / "classifier.onnx"


def test_import_as_vision_package_from_another_folder(tmp_path):
    """Team repo layout: <repo>/computer_vision/ is this folder, code runs from <repo>."""
    try:
        os.symlink(ROOT, tmp_path / "computer_vision", target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("cannot create a symlink here (Windows without developer mode)")
    code = (
        "from computer_vision.classifier import VisionClassifier, classify, VISION_DIR; "
        "assert callable(classify); "
        "print(VisionClassifier().model_path)"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True, check=True
    )
    assert out.stdout.strip().endswith(os.path.join("models", "classifier.onnx"))


@pytest.mark.skipif(
    not (ROOT / "models" / "classifier.onnx").is_file(), reason="no trained model here"
)
def test_real_model_gives_the_same_answer_as_the_onnx_classifier():
    pytest.importorskip("onnxruntime")
    from smartbin_vision.classifier import OnnxClassifier

    module = load_entry()
    img = np.random.default_rng(0).integers(0, 256, (200, 300, 3), dtype=np.uint8)
    tta = module.VisionClassifier().tta  # same setting as the live pipeline (model.tta)
    direct = OnnxClassifier(ROOT / "models" / "classifier.onnx", tta=tta).predict(img)
    result = module.classify(img)
    assert result["scores"] == direct
    assert result["label"] == max(direct, key=lambda c: direct[c])


def test_team_repo_root_finds_the_vision_folder_for_the_pipeline(tmp_path):
    """Contract option A from the team repo root: smartbin_vision must use computer_vision/."""
    try:
        os.symlink(ROOT, tmp_path / "computer_vision", target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("cannot create a symlink here (Windows without developer mode)")
    code = (
        "import computer_vision.classifier; "
        "from smartbin_vision.config import PROJECT_ROOT; print(PROJECT_ROOT)"
    )
    env = {k: v for k, v in os.environ.items() if k != "SMARTBIN_HOME"}
    out = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    assert Path(out.stdout.strip()) == ROOT
