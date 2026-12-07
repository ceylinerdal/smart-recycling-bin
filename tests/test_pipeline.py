"""Live pipeline on frame lists (no camera): one message per item, retakes,
thresholds, early decision."""

import json
from dataclasses import replace

import numpy as np

from smartbin_vision.types import UNCERTAIN


def test_pipeline_end_to_end(helpers, tmp_path):
    frames = [helpers.empty()] * 6 + [helpers.item()] * 8 + [helpers.empty()] * 3
    pipe, got, store = helpers.pipeline(frames, [(0.05, 0.9, 0.05)], tmp_path)
    assert pipe.run() == 1
    r = got[0]
    assert r.label == "plastic" and r.retakes == 0 and r.item_id == 1
    line = json.loads(store.results_file.read_text(encoding="utf-8").strip())
    assert line["label"] == "plastic"
    assert len(list((tmp_path / "images").rglob("*.jpg"))) == 1


def test_pipeline_retakes_then_uncertain(helpers, tmp_path):
    frames = [helpers.empty()] * 6 + [helpers.item()] * 12
    low = (0.4, 0.35, 0.25)
    pipe, got, _ = helpers.pipeline(frames, [low, low, low], tmp_path)
    pipe.run(max_items=1)
    assert got[0].label == UNCERTAIN and got[0].retakes == 2


def test_pipeline_retake_recovers(helpers, tmp_path):
    frames = [helpers.empty()] * 6 + [helpers.item()] * 12
    pipe, got, _ = helpers.pipeline(frames, [(0.5, 0.3, 0.2), (0.05, 0.05, 0.9)], tmp_path)
    pipe.run(max_items=1)
    assert got[0].label == "metal" and got[0].retakes == 1


def test_pipeline_classifies_the_item_crop(helpers, tmp_path, monkeypatch):
    frames = [helpers.empty()] * 6 + [helpers.item(x=300, y=200, size=120)] * 8
    pipe, got, _ = helpers.pipeline(frames, [(0.1, 0.8, 0.1)], tmp_path)
    seen = []
    predict = pipe.classifier.predict
    monkeypatch.setattr(
        pipe.classifier, "predict", lambda img: (seen.append(img.shape), predict(img))[1]
    )
    pipe.run(max_items=1)
    assert got and seen
    h, w = seen[0][:2]
    assert h < 480 * 0.5 and w < 640 * 0.5  # the model saw the item, not the chamber


def test_pipeline_skips_dark_chamber(helpers, tmp_path):
    dark = np.zeros((480, 640, 3), dtype=np.uint8)
    frames = [helpers.empty()] * 6 + [dark] * 10 + [helpers.empty()] * 3
    pipe, got, _ = helpers.pipeline(frames, [(0.9, 0.05, 0.05)], tmp_path)
    pipe.run()
    assert got == []  # lights out is not an item
    assert pipe.too_dark is False  # light came back at the end


def test_class_threshold_makes_unsure_paper_uncertain(helpers, tmp_path):
    frames = [helpers.empty()] * 6 + [helpers.item()] * 12
    pipe, got, _ = helpers.pipeline(frames, [(0.8, 0.1, 0.1)], tmp_path)
    pipe.cfg = replace(pipe.cfg, model=replace(pipe.cfg.model, class_thresholds={"paper": 0.85}))
    pipe.run(max_items=1)
    assert got[0].label == UNCERTAIN and got[0].retakes == 2  # 0.80 paper is not enough


def test_class_threshold_does_not_touch_other_classes(helpers, tmp_path):
    frames = [helpers.empty()] * 6 + [helpers.item()] * 12
    pipe, got, _ = helpers.pipeline(frames, [(0.1, 0.1, 0.8)], tmp_path)
    pipe.cfg = replace(pipe.cfg, model=replace(pipe.cfg.model, class_thresholds={"paper": 0.85}))
    pipe.run(max_items=1)
    assert got[0].label == "metal"


def _sent_at(helpers, frames, outputs, tmp_path, early_frames):
    """Frame index (0-based) at which each message was sent."""
    pipe, got, _ = helpers.pipeline(frames, outputs, tmp_path, early_frames=early_frames)
    sent = []
    i = 0
    while True:
        out = pipe.step()
        if out is False:
            break
        if out is not None:
            sent.append((i, out))
        i += 1
    assert [r for _, r in sent] == got
    return sent


def test_early_decision_is_faster_when_sure(helpers, tmp_path):
    frames = [helpers.empty()] * 6 + [helpers.item()] * 12 + [helpers.empty()] * 3
    sure = [(0.05, 0.05, 0.9)]
    normal = _sent_at(helpers, frames, sure, tmp_path / "a", early_frames=0)
    early = _sent_at(helpers, frames, sure, tmp_path / "b", early_frames=2)
    assert len(normal) == len(early) == 1  # one message per item either way
    assert early[0][1].label == normal[0][1].label == "metal"
    assert early[0][0] < normal[0][0]
    assert early[0][1].retakes == 0


def test_early_decision_needs_the_margin_and_agreement(helpers, tmp_path):
    frames = [helpers.empty()] * 6 + [helpers.item()] * 12 + [helpers.empty()] * 3
    # 0.72 is sure (threshold 0.70) but not by the 0.05 early margin -> normal path, same timing
    just_sure = [(0.14, 0.14, 0.72)]
    normal = _sent_at(helpers, frames, just_sure, tmp_path / "a", early_frames=0)
    early = _sent_at(helpers, frames, just_sure, tmp_path / "b", early_frames=2)
    assert [i for i, _ in early] == [i for i, _ in normal]
    # two sure looks that disagree -> no early decision either
    flip = [(0.9, 0.05, 0.05), (0.05, 0.05, 0.9), (0.9, 0.05, 0.05), (0.05, 0.05, 0.9)]
    early = _sent_at(helpers, frames, flip, tmp_path / "c", early_frames=2)
    assert len(early) == 1 and early[0][0] == normal[0][0]


def test_early_decision_counts_a_settling_item_once(helpers, tmp_path):
    # Decided early, then the item rolls on and shows another side (other colours, other
    # place) before it lies still: without re-anchoring, the swap rule would see "a different
    # item" and send a second message for the same item.
    def rolled(x, colour):
        f = helpers.empty()
        f[200:320, x : x + 120] = colour
        return f

    frames = [helpers.empty()] * 6 + [helpers.item(x=300, y=200)] * 3
    frames += [rolled(300 + d, (200, 40, 40)) for d in (10, 20, 30, 40)]
    frames += [rolled(340, (200, 40, 40))] * 40 + [helpers.empty()] * 5
    sent = _sent_at(helpers, frames, [(0.05, 0.05, 0.9)], tmp_path, early_frames=2)
    assert len(sent) == 1


def test_no_early_decision_while_the_item_touches_the_border(helpers, tmp_path):
    # item held at the ROI border (an arm reaching in): wait, never decide early
    frames = [helpers.empty()] * 6 + [helpers.item(x=0, y=200)] * 12
    pipe, got, _ = helpers.pipeline(frames, [(0.05, 0.05, 0.9)], tmp_path, early_frames=2)
    for _ in range(6 + 12):
        pipe.step()
        assert not got or got[0].retakes == 0
        if pipe.trigger.state == "moving":
            assert not pipe.trigger.early_ok


def test_open_gate_after_a_decision_is_not_a_second_item(helpers, tmp_path):
    # Real bin: the backend opens a gate under the item (firmware: 1.5 s). The open lid looks
    # like a different item; it must not send a second message (a second gate command).
    def open_lid():
        f = helpers.empty()
        f[150:350, 220:440] = (90, 60, 120)
        return f

    frames = [helpers.empty()] * 8 + [helpers.item()] * 10
    frames += [open_lid()] * 45 + [helpers.empty()] * 15
    for early in (0, 2):
        pipe, got, _ = helpers.pipeline(
            frames, [(0.05, 0.9, 0.05)], tmp_path / str(early), early_frames=early
        )
        pipe.run()
        assert [r.label for r in got] == ["plastic"]
