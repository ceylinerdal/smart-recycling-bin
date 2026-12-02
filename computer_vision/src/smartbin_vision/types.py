"""The contract between vision and the backend (Tolgahan).

Only this object leaves the vision subsystem. It contains no image and no personal data.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime

UNCERTAIN = "uncertain"


@dataclass(frozen=True)
class ClassificationResult:
    item_id: int
    label: str  # one of the classes, or "uncertain"
    confidence: float  # probability of `label` (0-1)
    probs: dict[str, float]  # probability per class
    retakes: int = 0  # how many extra photos were needed
    latency_ms: float = 0.0  # trigger -> result
    model_version: str = "unknown"
    timestamp: str = field(
        default_factory=lambda: datetime.now(UTC).isoformat(timespec="milliseconds")
    )

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)
