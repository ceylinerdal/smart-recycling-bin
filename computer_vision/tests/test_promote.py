"""smartbin promote: new model goes live, the old one is kept."""

import json

import pytest

from smartbin_vision.promote import model_version, promote


def make_model(folder, version, onnx=True):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "classifier.pt").write_text(f"pt {version}")
    if onnx:
        (folder / "classifier.onnx").write_text(f"onnx {version}")
    (folder / "classifier.json").write_text(json.dumps({"version": version}))
    (folder / "train_history.json").write_text("{}")


def test_promote_moves_old_model_to_its_version_folder(tmp_path):
    models = tmp_path / "models"
    make_model(models, "old-1")
    make_model(models / "exp_new", "new-2")
    backup = promote(models / "exp_new", models)
    assert backup is not None and backup == (models / "old-1").resolve()
    assert (backup / "classifier.onnx").read_text() == "onnx old-1"
    assert model_version(models) == "new-2"
    assert (models / "classifier.onnx").read_text() == "onnx new-2"
    assert (models / "exp_new" / "classifier.onnx").is_file()  # candidate is copied, not moved


def test_promote_can_go_back(tmp_path):
    models = tmp_path / "models"
    make_model(models, "old-1")
    make_model(models / "exp_new", "new-2")
    promote(models / "exp_new", models)
    promote(models / "old-1", models, backup_name="new_tried")
    assert model_version(models) == "old-1"
    assert model_version(models / "new_tried") == "new-2"


def test_promote_without_onnx_says_how_to_export(tmp_path):
    models = tmp_path / "models"
    make_model(models, "old-1")
    make_model(models / "exp_new", "new-2", onnx=False)
    with pytest.raises(FileNotFoundError, match="smartbin export"):
        promote(models / "exp_new", models)
    assert model_version(models) == "old-1"  # nothing changed


def test_promote_never_overwrites_a_backup(tmp_path):
    models = tmp_path / "models"
    make_model(models, "same")
    make_model(models / "same", "same")
    make_model(models / "exp_new", "new-2")
    with pytest.raises(FileExistsError):
        promote(models / "exp_new", models)
    assert model_version(models) == "same"


def test_promote_into_empty_models_folder(tmp_path):
    models = tmp_path / "models"
    make_model(tmp_path / "exp", "first")
    assert promote(tmp_path / "exp", models) is None
    assert model_version(models) == "first"


def test_promote_unknown_folder(tmp_path):
    with pytest.raises(FileNotFoundError, match="no such folder"):
        promote(tmp_path / "nope", tmp_path / "models")
