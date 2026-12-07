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


def keys(text):
    return [ord(c) for c in text]


def test_item_name_from_window_keys():
    from smartbin_vision.viewer import name_from_keys

    known = ["blue can", "cup"]
    assert name_from_keys(keys("blue can") + [13], known, "metal-3")[0] == "blue can"
    assert name_from_keys([13], known, "metal-3")[0] == "metal-3"  # Enter alone = new item
    assert name_from_keys(keys("2"), known, "metal-3")[0] == "cup"  # 2 = earlier item
    assert name_from_keys(keys("9"), known, "x")[0] is None  # no 9th item: typed as text
    assert name_from_keys(keys("can2") + [13], known, "x")[0] == "can2"  # digit inside a name
    assert name_from_keys(keys("cax") + [127] + keys("n") + [13], known, "x")[0] == "can"
    assert name_from_keys(keys("ab") + [27], known, "x")[0] == ""  # Esc = no name
    assert name_from_keys(keys("a/b"), known, "x") == (None, "ab")  # what the window shows


def test_old_file_without_names_gets_the_new_column(tmp_path):
    from smartbin_vision.livetest import FIELDS

    path = tmp_path / "livetest_old.csv"
    old_fields = [f for f in FIELDS if f != "item"]
    path.write_text(",".join(old_fields) + '\n1,metal,metal,right,0.9,20.0,0,"{""metal"": 0.9}"\n')
    assert read_rows(path)[0]["item"] == ""
    append_row(path, make_row(result(2, "paper"), "paper", "newspaper"))
    rows = read_rows(path)
    assert path.read_text().splitlines()[0] == ",".join(FIELDS)
    assert [(r["item_id"], r["item"], r["truth"]) for r in rows] == [
        ("1", "", "metal"),
        ("2", "newspaper", "paper"),
    ]


def test_report_counts_distinct_items_and_repeats(tmp_path):
    from smartbin_vision.livetest import auto_name, known_items

    path = tmp_path / "live.csv"
    for i, (truth, label, item) in enumerate(
        [
            ("plastic", "plastic", "bottle"),
            ("plastic", "uncertain", "Bottle"),  # same item, other case
            ("plastic", "plastic", "bottle"),
            ("metal", "metal", "can"),
            ("paper", "paper", ""),  # unnamed: its own item
            ("paper", "paper", ""),
            ("metal", "metal", "bottle"),  # same name, other class = other item
        ],
        1,
    ):
        append_row(path, make_row(result(i, label), truth, item))
    rows = read_rows(path)
    rep = report(rows)
    assert (rep["items"], rep["distinct_items"], rep["unnamed"]) == (7, 5, 2)
    assert rep["repeated_items"] == {"plastic/bottle": ["right", "uncertain", "right"]}
    text = format_report(rep)
    assert "distinct items 5 in 7 attempts (2 without a name" in text
    assert "repeat: plastic/bottle x3: right, uncertain, right" in text
    assert known_items(rows, "plastic") == ["bottle"]
    assert known_items(rows, "metal") == ["can", "bottle"]
    assert auto_name(rows, "metal") == "metal-1"
    rows.append(make_row(result(8, "metal"), "metal", "metal-1"))
    assert auto_name(rows, "metal") == "metal-2"


def test_short_live_label_uses_the_pipeline_thresholds():
    from smartbin_vision.viewer import short_live_label

    th = {"paper": 0.80, "plastic": 0.90}
    assert short_live_label({"paper": 0.05, "plastic": 0.04, "metal": 0.91}, 0.7, th) == (
        "METAL 0.91",
        True,
    )
    assert short_live_label({"paper": 0.1, "plastic": 0.88, "metal": 0.02}, 0.7, th) == (
        "? plastic 0.88",
        False,
    )
