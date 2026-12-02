"""Runtime records: one JSON line per sort + the cropped chamber image (optional).

    runtime/results.jsonl
    runtime/images/2026-12-01/000042_plastic.jpg

`purge_old_images` enforces the retention period from configs (KVKK storage limitation);
`purge_all_images` (`smartbin purge`) deletes every runtime image at once, e.g. after a test.
"""

from __future__ import annotations

import logging
import shutil
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np

from .io_utils import imwrite
from .types import ClassificationResult

log = logging.getLogger(__name__)


class RuntimeStore:
    def __init__(self, root: Path, store_images: bool = True, retention_days: int = 30):
        self.root = Path(root)
        self.store_images = store_images
        self.retention_days = retention_days
        self.images_dir = self.root / "images"
        self.results_file = self.root / "results.jsonl"
        self.root.mkdir(parents=True, exist_ok=True)

    def save(self, result: ClassificationResult, chamber_img: np.ndarray | None) -> None:
        with self.results_file.open("a", encoding="utf-8") as f:
            f.write(result.to_json() + "\n")
        if self.store_images and chamber_img is not None:
            day = date.today().isoformat()
            imwrite(self.images_dir / day / f"{result.item_id:06d}_{result.label}.jpg", chamber_img)

    def purge_old_images(self, today: date | None = None) -> int:
        """Delete day folders older than retention_days. Returns how many were removed."""
        if not self.images_dir.exists():
            return 0
        today = today or date.today()
        limit = today - timedelta(days=self.retention_days)
        removed = 0
        for d in self.images_dir.iterdir():
            try:
                folder_day = datetime.strptime(d.name, "%Y-%m-%d").date()
            except ValueError:
                continue
            if d.is_dir() and folder_day < limit:
                shutil.rmtree(d)
                removed += 1
        if removed:
            log.info("retention: removed %d image folder(s) older than %s", removed, limit)
        return removed

    def purge_all_images(self, results: bool = False) -> int:
        """Delete every stored runtime image now (e.g. after a live test where hands or the
        room were in view). With `results`, also delete results.jsonl (labels only, no
        images). Returns how many image files were removed. The dataset is not touched."""
        removed = 0
        if self.images_dir.exists():
            removed = sum(1 for p in self.images_dir.rglob("*") if p.is_file())
            shutil.rmtree(self.images_dir)
        if results and self.results_file.exists():
            self.results_file.unlink()
        log.info("removed %d runtime image file(s)%s", removed, " and results" if results else "")
        return removed

    def next_item_id(self) -> int:
        if not self.results_file.exists():
            return 1
        with self.results_file.open(encoding="utf-8") as f:
            return sum(1 for _ in f) + 1
