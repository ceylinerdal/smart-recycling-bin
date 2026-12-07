"""Settings: package defaults, local overrides, the ROI saved from preview / `smartbin roi`."""

import pytest

from smartbin_vision.config import load_config


def test_config_loads_defaults():
    cfg = load_config()
    assert "paper" in cfg.classes
    assert 0 < cfg.model.confidence_threshold < 1
    assert cfg.model.providers == ("CPUExecutionProvider",)


def test_config_providers_override_is_tuple(tmp_path):
    extra = tmp_path / "extra.yaml"
    extra.write_text("model:\n  providers: [CoreMLExecutionProvider, CPUExecutionProvider]\n")
    cfg = load_config(extra)
    assert cfg.model.providers == ("CoreMLExecutionProvider", "CPUExecutionProvider")


def test_save_local_roi_replaces_line_and_keeps_comments(tmp_path):
    from smartbin_vision.config import save_local_roi

    local = tmp_path / "local.yaml"
    local.write_text(
        "# my laptop\ncamera:\n  index: 1   # webcam\n\nroi: [0.30, 0.50, 0.40, 0.45]\n"
    )
    save_local_roi((0.1, 0.2, 0.3, 0.4), local)
    text = local.read_text()
    assert "# my laptop" in text and "index: 1   # webcam" in text
    assert text.count("roi:") == 1 and "roi: [0.100, 0.200, 0.300, 0.400]" in text
    assert load_config(local).roi == (0.1, 0.2, 0.3, 0.4)


def test_save_local_roi_creates_or_appends(tmp_path):
    from smartbin_vision.config import save_local_roi

    new = tmp_path / "configs" / "local.yaml"
    save_local_roi((0.0, 0.0, 1.0, 1.0), new)
    assert load_config(new).roi == (0.0, 0.0, 1.0, 1.0)
    other = tmp_path / "other.yaml"
    other.write_text("camera:\n  index: 1\n")
    save_local_roi((0.2, 0.2, 0.5, 0.5), other)
    assert load_config(other).camera.index == 1 and load_config(other).roi == (0.2, 0.2, 0.5, 0.5)


def test_save_local_roi_rejects_bad_values(tmp_path):
    from smartbin_vision.config import save_local_roi

    with pytest.raises(ValueError):
        save_local_roi((0.5, 0.5, 1.5, 0.2), tmp_path / "local.yaml")


def test_roi_command_sets_and_shows_the_roi(monkeypatch, capsys):
    import smartbin_vision.config as config
    from smartbin_vision.cli import main

    saved = []
    monkeypatch.setattr(config, "save_local_roi", lambda roi, path=None: saved.append(roi) or "x")
    assert main(["roi", "0.3", "0.55", "0.4", "0.35"]) == 0
    assert saved == [(0.3, 0.55, 0.4, 0.35)]
    assert main(["roi", "0.3", "0.8", "0.4", "0.35"]) == 2  # sticks out of the frame
    assert len(saved) == 1
    assert main(["roi"]) == 0 and "roi:" in capsys.readouterr().out
