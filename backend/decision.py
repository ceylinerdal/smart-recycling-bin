from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

BinName = Literal["metal", "plastic", "paper"]
ArduinoCommand = Literal["P", "K"] | None


@dataclass(frozen=True)
class SortDecision:
    final_bin: BinName
    arduino_command: ArduinoCommand
    reason: str
    mismatch: bool


def decide(vision_label: str | None, metal_detected: bool) -> SortDecision:
    if metal_detected:
        reason = "sensor_metal_no_vision" if vision_label is None else "sensor_metal"
        return SortDecision(
            final_bin="metal",
            arduino_command=None,
            reason=reason,
            mismatch=False,
        )

    if vision_label == "plastic":
        return SortDecision(
            final_bin="plastic",
            arduino_command="P",
            reason="vision_plastic",
            mismatch=False,
        )

    if vision_label == "metal":
        return SortDecision(
            final_bin="paper",
            arduino_command="K",
            reason="vision_metal_without_sensor",
            mismatch=True,
        )

    if vision_label == "paper":
        return SortDecision(
            final_bin="paper",
            arduino_command="K",
            reason="vision_paper",
            mismatch=False,
        )

    return SortDecision(
        final_bin="paper",
        arduino_command="K",
        reason=f"default_{vision_label or 'no_vision'}",
        mismatch=False,
    )