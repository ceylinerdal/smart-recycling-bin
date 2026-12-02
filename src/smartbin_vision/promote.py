"""Make a newly trained model the live one, and keep the old one.

    models/exp_own25/   classifier.pt, classifier.onnx, classifier.json, train_history.json
            |  smartbin promote models/exp_own25
            v
    models/             the same files (live model, used by run / classify / preview)
    models/<old version>/   the previous live model, moved here first

Nothing is deleted, so going back is `smartbin promote models/<old version>`.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

MODEL_FILES = ("classifier.pt", "classifier.onnx", "classifier.json", "train_history.json")
REQUIRED = ("classifier.onnx", "classifier.json")


def model_version(folder: Path) -> str | None:
    meta = folder / "classifier.json"
    if not meta.is_file():
        return None
    return str(json.loads(meta.read_text(encoding="utf-8")).get("version") or "") or None


def promote(candidate: Path, models_dir: Path, backup_name: str | None = None) -> Path | None:
    """Copy the model in `candidate` to `models_dir`; the current live model is moved to
    `models_dir/<backup_name or its version>` first. Returns the backup folder (None if
    there was no live model)."""
    candidate, models_dir = candidate.resolve(), models_dir.resolve()
    if candidate == models_dir:
        raise ValueError("that folder is already the live model")
    if not candidate.is_dir():
        raise FileNotFoundError(f"no such folder: {candidate}")
    missing = [f for f in REQUIRED if not (candidate / f).is_file()]
    if missing:
        raise FileNotFoundError(
            f"{candidate} has no {', '.join(missing)}. Export it first:\n"
            f"  smartbin export --checkpoint {candidate / 'classifier.pt'} "
            f"--out {candidate / 'classifier.onnx'}"
        )

    live = [f for f in MODEL_FILES if (models_dir / f).is_file()]
    backup: Path | None = None
    if live:
        name = backup_name or model_version(models_dir) or "previous"
        backup = models_dir / name
        if backup.exists():
            raise FileExistsError(f"{backup} already exists - choose another name with --backup")
        backup.mkdir(parents=True)
        for f in live:
            shutil.move(str(models_dir / f), str(backup / f))

    models_dir.mkdir(parents=True, exist_ok=True)
    for f in MODEL_FILES:
        if (candidate / f).is_file():
            shutil.copy2(candidate / f, models_dir / f)
    return backup
