"""smartbin livetest: true labels after each live result -> report for the test plan."""

import json

from smartbin_vision.livetest import append_row, format_report, make_row, outcome, read_rows, report
from smartbin_vision.types import ClassificationResult


def result(item_id, label, conf=0.9, latency=200.0):
    return ClassificationResult(
        item_id=item_id, label=label, confidence=conf, probs={label: conf}, latency_ms=latency
    )


def test_outcome_counts_uncertain_as_safe_not_right():
    assert outcome("metal", "metal") == "right"
    assert outcome("metal", "uncertain") == "uncertain"
    assert outcome("metal", "paper") == "wrong"


def test_report_numbers_and_criteria(tmp_path):
    csv_path = tmp_path / "live.csv"
    answers = (
        [("paper", "paper")] * 7
        + [("plastic", "plastic")] * 6
        + [("plastic", "uncertain")]
        + [("metal", "metal")] * 5
        + [("metal", "paper")]  # metal confidently wrong -> must fail
    )
    for i, (truth, label) in enumerate(answers, 1):
        append_row(csv_path, make_row(result(i, label, latency=100.0 + i), truth))
    rows = read_rows(csv_path)
    assert len(rows) == 20 and json.loads(rows[0]["probs"]) == {"paper": 0.9}
    rep = report(rows)
    assert (rep["right"], rep["uncertain"], rep["wrong"]) == (18, 1, 1)
    assert rep["right_or_uncertain"] == 19 / 20
    assert rep["metal_confident_wrong"] == 1
    assert rep["latency_ms_max"] == 120.0
    assert rep["per_class"]["metal"] == {"right": 5, "uncertain": 0, "wrong": 1, "n": 6}
    assert rep["pass"] == {
        "right_or_uncertain_90": True,
        "no_confident_wrong_metal": False,
        "latency_under_1s": True,
    }
    text = format_report(rep)
    assert "FAIL  no_confident_wrong_metal" in text and "19/20" in text


def test_report_fails_on_slow_or_too_many_wrong():
    rows = [make_row(result(1, "paper", latency=1500.0), "paper")]
    rows += [make_row(result(2, "metal"), "plastic")]
    rep = report(rows)
    assert not rep["pass"]["latency_under_1s"]
    assert not rep["pass"]["right_or_uncertain_90"]
    assert rep["non_metal_called_metal"] == 1
    rep = report(
        [make_row(result(3, "plastic"), "paper"), make_row(result(4, "plastic"), "plastic")]
    )
    assert rep["non_plastic_called_plastic"] == 1


def test_empty_report():
    assert format_report(report([])) == "no items answered"


def test_stopped_test_files_combine_in_order(tmp_path):
    from smartbin_vision.livetest import livetest_files, read_many

    assert livetest_files(tmp_path / "missing") == []
    first = tmp_path / "livetest_20261204_133339.csv"
    second = tmp_path / "livetest_20261204_133843.csv"
    append_row(second, make_row(result(5, "metal"), "metal"))
    append_row(first, make_row(result(1, "paper"), "plastic"))
    append_row(first, make_row(result(2, "paper"), "paper"))
    (tmp_path / "notes.csv").write_text("x\n")
    files = livetest_files(tmp_path)
    assert files == [first, second]
    rows = read_many(files)
    assert [r["item_id"] for r in rows] == ["1", "2", "5"]
    rep = report(rows)
    assert (rep["items"], rep["right"], rep["wrong"]) == (3, 2, 1)


def test_livetest_report_command_needs_no_camera(tmp_path, capsys):
    from smartbin_vision.cli import main

    a, b = tmp_path / "livetest_1.csv", tmp_path / "livetest_2.csv"
    for i in range(9):
        append_row(a, make_row(result(i, "paper"), "paper"))
    append_row(b, make_row(result(9, "uncertain"), "metal"))
    assert main(["livetest", "--report", str(a), str(b)]) == 0
    out = capsys.readouterr().out
    assert "items 10: right 9, uncertain 1, wrong 0" in out
    assert "PASS  right_or_uncertain_90" in out
