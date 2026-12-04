"""Live test in the bin: drop items one by one, tell the program the true class after each
result, get the numbers for the test report.

    smartbin livetest --camera 1 --items 20

After every result the window waits for the true class (p / l / m, x = skip the item,
q = stop). Each answer is appended at once to runtime/livetest/livetest_<time>.csv
(labels and numbers only, no image), so nothing is lost if the program stops.

    smartbin livetest --resume          continue the newest test file up to --items in total
    smartbin livetest --report [CSV..]  report without a camera (default: every test file)

Pass criteria (week plan): right or `uncertain` >= 90 % (18/20), a metal item never gets a
confident wrong label, every result under 1 s.
"""

from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path
from typing import Any

from .types import UNCERTAIN, ClassificationResult

FIELDS: list[str] = [
    "item_id",
    "truth",
    "label",
    "outcome",
    "confidence",
    "latency_ms",
    "retakes",
    "probs",
]
MIN_OK_RATIO = 0.90
MAX_LATENCY_MS = 1000.0


def outcome(truth: str, label: str) -> str:
    """right / uncertain / wrong (uncertain is a safe answer: the backend falls back)."""
    if label == truth:
        return "right"
    return "uncertain" if label == UNCERTAIN else "wrong"


def make_row(result: ClassificationResult, truth: str) -> dict[str, Any]:
    return {
        "item_id": result.item_id,
        "truth": truth,
        "label": result.label,
        "outcome": outcome(truth, result.label),
        "confidence": result.confidence,
        "latency_ms": result.latency_ms,
        "retakes": result.retakes,
        "probs": json.dumps(result.probs),
    }


def append_row(path: Path, row: dict[str, Any]) -> None:
    new = not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            writer.writeheader()
        writer.writerow(row)


def read_rows(path: Path) -> list[dict[str, Any]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def livetest_files(folder: Path) -> list[Path]:
    """Live-test CSV files in `folder`, oldest first (the name holds the start time)."""
    return sorted(folder.glob("livetest_*.csv")) if folder.is_dir() else []


def read_many(paths: list[Path]) -> list[dict[str, Any]]:
    """Rows of several test files as one test (a test stopped and started again)."""
    return [row for p in paths for row in read_rows(p)]


def report(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    count = {k: sum(r["outcome"] == k for r in rows) for k in ("right", "uncertain", "wrong")}
    latencies = [float(r["latency_ms"]) for r in rows]
    metal_wrong = sum(r["truth"] == "metal" and r["outcome"] == "wrong" for r in rows)
    called_metal = sum(r["label"] == "metal" and r["truth"] != "metal" for r in rows)
    # Plastic opens its gate on vision alone (metal needs the sensor, the rest goes to paper),
    # so a wrong "plastic" is the vision mistake that sorts an item wrongly by itself.
    called_plastic = sum(r["label"] == "plastic" and r["truth"] != "plastic" for r in rows)
    per_class = {}
    for c in sorted({r["truth"] for r in rows}):
        sub = [r for r in rows if r["truth"] == c]
        per_class[c] = {k: sum(r["outcome"] == k for r in sub) for k in count} | {"n": len(sub)}
    ok_ratio = (count["right"] + count["uncertain"]) / n if n else 0.0
    max_latency = max(latencies, default=0.0)
    return {
        "items": n,
        **count,
        "accuracy": count["right"] / n if n else 0.0,
        "uncertain_rate": count["uncertain"] / n if n else 0.0,
        "right_or_uncertain": ok_ratio,
        "metal_confident_wrong": metal_wrong,
        "non_metal_called_metal": called_metal,
        "non_plastic_called_plastic": called_plastic,
        "latency_ms_median": statistics.median(latencies) if latencies else 0.0,
        "latency_ms_max": max_latency,
        "per_class": per_class,
        "pass": {
            "right_or_uncertain_90": n > 0 and ok_ratio >= MIN_OK_RATIO,
            "no_confident_wrong_metal": metal_wrong == 0,
            "latency_under_1s": n > 0 and max_latency < MAX_LATENCY_MS,
        },
    }


def format_report(rep: dict[str, Any]) -> str:
    n = rep["items"]
    if n == 0:
        return "no items answered"
    lines = [
        f"items {n}: right {rep['right']}, uncertain {rep['uncertain']}, wrong {rep['wrong']}",
        f"accuracy {100 * rep['accuracy']:.1f} %, uncertain {100 * rep['uncertain_rate']:.1f} %, "
        f"right or uncertain {rep['right'] + rep['uncertain']}/{n} "
        f"({100 * rep['right_or_uncertain']:.1f} %)",
        f"metal item -> confident wrong label: {rep['metal_confident_wrong']}   "
        f"non-metal -> 'metal': {rep['non_metal_called_metal']}   "
        f"non-plastic -> 'plastic' (wrong gate): {rep['non_plastic_called_plastic']}",
        f"latency median {rep['latency_ms_median']:.0f} ms, max {rep['latency_ms_max']:.0f} ms",
    ]
    for c, s in rep["per_class"].items():
        lines.append(
            f"  {c:8s} {s['right']}/{s['n']} right, {s['uncertain']} uncertain, {s['wrong']} wrong"
        )
    lines.append("criteria:")
    for name, ok in rep["pass"].items():
        lines.append(f"  {'PASS' if ok else 'FAIL'}  {name}")
    return "\n".join(lines)
