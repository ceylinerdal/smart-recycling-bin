from __future__ import annotations

import random
from datetime import datetime, timedelta, timezone
from pathlib import Path

from backend.config import BACKEND_DIR
from backend.decision import decide
from backend.storage import Storage


def seed(db_path: Path = BACKEND_DIR / "data" / "sample_smartbin.db", count: int = 40) -> None:
    if db_path.exists():
        db_path.unlink()

    storage = Storage(db_path)
    rng = random.Random(42)
    now = datetime.now(timezone.utc)
    fill = {"metal": 5, "plastic": 10, "paper": 8}

    samples = [
        ("plastic", False, "plastic", 0.94),
        ("paper", False, "paper", 0.89),
        ("metal", True, "metal", 0.96),
        ("plastic", True, "metal", 0.82),
        ("metal", False, "paper", 0.78),
        ("uncertain", False, "paper", 0.61),
        (None, True, "metal", None),
    ]

    for i in range(1, count + 1):
        vision_label, metal_detected, true_label, conf = rng.choice(samples)
        ts = (now - timedelta(minutes=(count - i) * 7)).isoformat(timespec="milliseconds")
        decision = decide(vision_label=vision_label, metal_detected=metal_detected)

        probs = None
        if conf is not None:
            rem = round((1.0 - conf) / 2.0, 4)
            probs = {"paper": rem, "plastic": rem, "metal": rem}
            if vision_label in probs:
                probs[vision_label] = conf

        storage.log_sort(
            item_id=i if vision_label is not None else None,
            vision_label=vision_label,
            confidence=conf,
            probs=probs,
            retakes=0 if (conf or 0) > 0.85 else 1,
            latency_ms=round(rng.uniform(18.0, 95.0), 1) if vision_label is not None else None,
            model_version="mobilenet_v3_large-20261202-2140" if vision_label is not None else None,
            metal_detected=metal_detected,
            final_bin=decision.final_bin,
            reason=decision.reason,
            mismatch=decision.mismatch,
            timestamp=ts,
            true_label=true_label,
        )

        fill[decision.final_bin] = min(100, fill[decision.final_bin] + rng.randint(1, 4))
        storage.log_fill_level(fill["metal"], fill["plastic"], fill["paper"], timestamp=ts)

    storage.close()


if __name__ == "__main__":
    seed()