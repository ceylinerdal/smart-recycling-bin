"""Numbers for the test report (Eren & Zeynep) and for finding weak spots.

Writes to models/eval/:
    report.json              accuracy, per-class precision / recall / F1, and accuracy per
                             source (e.g. TrashNet vs our own camera photos)
    confusion_matrix.png     rows = true class, columns = predicted
    mistakes.csv             every wrong prediction with confidence -> look at these photos
"""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from typing import cast

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..platform import best_torch_device, default_num_workers
from .data import ManifestDataset
from .train import load_checkpoint

log = logging.getLogger(__name__)


def evaluate(
    checkpoint: Path,
    manifest: Path,
    out_dir: Path,
    split: str = "test",
    source: str | None = None,
) -> dict:
    import matplotlib

    matplotlib.use("Agg")  # no window needed, works headless on any OS
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix

    device = best_torch_device()
    model, ckpt = load_checkpoint(checkpoint, device)
    classes = tuple(ckpt["classes"])
    ds = ManifestDataset(manifest, split, classes, ckpt["input_size"], train=False, source=source)
    dl = DataLoader(ds, batch_size=32, shuffle=False, num_workers=default_num_workers())

    probs_all = []
    with torch.no_grad():
        for x, _ in dl:
            probs_all.append(torch.softmax(model(x.to(device)), 1).cpu().numpy())
    probs = np.concatenate(probs_all)
    y_true, y_pred = ds.labels(), probs.argmax(1)

    # output_dict=True always returns a dict (the str type is for output_dict=False)
    report = cast(
        dict,
        classification_report(
            y_true,
            y_pred,
            labels=list(range(len(classes))),
            target_names=list(classes),
            output_dict=True,
            zero_division=0,  # pyright: ignore[reportArgumentType]
        ),
    )
    report["split"], report["n_images"] = split, int(len(y_true))
    report["source_filter"] = source
    report["by_source"] = {}
    sources = np.array([r.get("source", "") for r in ds.rows])
    for src in sorted(set(sources)):
        m = sources == src
        report["by_source"][src] = {
            "n_images": int(m.sum()),
            "accuracy": float((y_true[m] == y_pred[m]).mean()),
            "recall": {
                c: float((y_pred[m & (y_true == i)] == i).mean())
                for i, c in enumerate(classes)
                if (m & (y_true == i)).any()
            },
        }
        log.info(
            "  %-16s n=%4d  accuracy %.3f", src, int(m.sum()), report["by_source"][src]["accuracy"]
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(classes))))
    fig, ax = plt.subplots(figsize=(5, 5))
    ConfusionMatrixDisplay(cm, display_labels=classes).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Confusion matrix ({split}{', ' + source if source else ''}, n={len(y_true)})")
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    with (out_dir / "mistakes.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["path", "true", "pred", "confidence"])
        for row, t, p, pr in zip(ds.rows, y_true, y_pred, probs, strict=True):
            if t != p:
                w.writerow([row["path"], classes[t], classes[p], f"{pr[p]:.3f}"])

    log.info(
        "%s accuracy: %.3f on %d images -> %s", split, report["accuracy"], len(y_true), out_dir
    )
    return report
