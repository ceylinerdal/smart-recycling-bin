"""Live test in the bin: drop items one by one, tell the program the true class after each
result, get the numbers for the test report.

    smartbin livetest --camera 1 --items 20

After every result the window waits for the true class (p / l / m, x = skip the item,
q = stop), then for the item's name: type a new name + Enter, press 1-9 to pick an item of
that class that was already dropped (a repeat), or just Enter for an automatic name
("metal-3"). Each answer is appended at once to runtime/livetest/livetest_<time>.csv
(labels, names and numbers only, no image), so nothing is lost if the program stops.

The report counts attempts and distinct items: the same item dropped twice is two attempts
but one item (the test plan asks for 20 different items). Rows without a name (files from
before names existed) count as one item each.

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
    "item",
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


def make_row(result: ClassificationResult, truth: str, item: str = "") -> dict[str, Any]:
    return {
        "item_id": result.item_id,
        "item": item.strip(),
        "truth": truth,
        "label": result.label,
        "outcome": outcome(truth, result.label),
        "confidence": result.confidence,
        "latency_ms": result.latency_ms,
        "retakes": result.retakes,
        "probs": json.dumps(result.probs),
    }


def append_row(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        with path.open(newline="", encoding="utf-8") as f:
            header = next(csv.reader(f), [])
        if header != FIELDS:  # older file (no "item" column): rewrite it with the new header
            old = read_rows(path)
            with path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=FIELDS)
                writer.writeheader()
                writer.writerows(old)
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            writer.writeheader()
        writer.writerow(row)


def read_rows(path: Path) -> list[dict[str, Any]]:
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["item"] = (r.get("item") or "").strip()
    return [{k: r.get(k, "") for k in FIELDS} for r in rows]


def item_key(row: dict[str, Any]) -> str:
    """One key per physical item: its name (per class), or the row itself when unnamed."""
    name = (row.get("item") or "").strip().lower()
    return f"{row['truth']}/{name}" if name else f"#row-{id(row)}"


def known_items(rows: list[dict[str, Any]], truth: str) -> list[str]:
    """Names already used for items of this class, first use first."""
    names: list[str] = []
    for r in rows:
        name = (r.get("item") or "").strip()
        if r["truth"] == truth and name and name.lower() not in {n.lower() for n in names}:
            names.append(name)
    return names


def auto_name(rows: list[dict[str, Any]], truth: str) -> str:
    """Next free automatic name for a new item of this class: "metal-1", "metal-2", ..."""
    used = {n.lower() for n in known_items(rows, truth)}
    k = 1
    while f"{truth}-{k}" in used:
        k += 1
    return f"{truth}-{k}"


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
    by_item: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_item.setdefault(item_key(r), []).append(r)
    repeated = {
        f"{rs[0]['truth']}/{rs[0]['item']}": [r["outcome"] for r in rs]
        for rs in by_item.values()
        if len(rs) > 1
    }
    return {
        "items": n,
        "distinct_items": len(by_item),
        "unnamed": sum(not (r.get("item") or "").strip() for r in rows),
        "repeated_items": repeated,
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
        f"distinct items {rep.get('distinct_items', n)} in {n} attempts"
        + (
            f" ({rep['unnamed']} without a name, each counted as its own item)"
            if rep.get("unnamed")
            else ""
        ),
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
    for name, outcomes in rep.get("repeated_items", {}).items():
        lines.append(f"  repeat: {name} x{len(outcomes)}: {', '.join(outcomes)}")
    lines.append("criteria:")
    for name, ok in rep["pass"].items():
        lines.append(f"  {'PASS' if ok else 'FAIL'}  {name}")
    return "\n".join(lines)
