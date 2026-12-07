"""`smartbin classify`: label still photos (files or folders) without camera or trigger,
and list the physical items the model gets wrong."""

from __future__ import annotations

from pathlib import Path


def classify_paths(paths: list[Path], classifier, classes: tuple[str, ...]) -> list[dict]:
    """Label every image under `paths`. If a parent folder is a class name, the row also
    says whether the label is right (data/raw/phone/metal/blue_can/IMG_1.jpg -> metal)."""
    from .io_utils import imread

    exts = {".jpg", ".jpeg", ".png"}
    files: list[Path] = []
    for p in paths:
        files += [p] if p.is_file() else sorted(f for f in p.rglob("*") if f.suffix.lower() in exts)
    rows = []
    for f in files:
        img = imread(f)
        if img is None:
            continue
        probs = classifier.predict(img)
        label = max(probs, key=lambda k: probs[k])
        truth = next(
            (part.lower() for part in reversed(f.parts[:-1]) if part.lower() in classes), None
        )
        rows.append(
            {
                "file": f,
                "label": label,
                "probs": probs,
                "truth": truth,
                "item": item_name(f, classes),
            }
        )
    return rows


def item_name(f: Path, classes: tuple[str, ...]) -> str | None:
    """Which physical item a photo shows: the number in a capture file name
    (paper_i007_... -> i007), else the folder between the class folder and the file
    (phone/metal/blue_can/IMG_1.jpg -> blue_can), else None."""
    from .capture import item_of

    number = item_of(f.name)
    if number is not None:
        return f"i{number:03d}"
    parent = f.parent.name
    if parent.lower() not in classes and f.parent.parent.name.lower() in classes:
        return parent
    return None


def item_mistakes(rows: list[dict]) -> list[dict]:
    """Items with at least one wrong photo, worst first: true class, item, photos,
    wrong photos and the label they were given most often."""
    groups: dict[tuple[str, str], list[dict]] = {}
    for r in rows:
        if r["truth"] is not None and r.get("item") is not None:
            groups.setdefault((r["truth"], r["item"]), []).append(r)
    out = []
    for (truth, item), rs in groups.items():
        wrong = [r["label"] for r in rs if r["label"] != truth]
        if wrong:
            given = max(set(wrong), key=wrong.count)
            out.append(
                {"truth": truth, "item": item, "photos": len(rs), "wrong": len(wrong), "as": given}
            )
    return sorted(out, key=lambda m: (-m["wrong"] / m["photos"], m["truth"], m["item"]))
