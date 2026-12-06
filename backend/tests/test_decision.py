import pytest

from backend.decision import decide


@pytest.mark.parametrize(
    "vision_label, metal_detected, expected_bin, expected_cmd, expected_mismatch",
    [
        ("metal", True, "metal", None, False),
        ("plastic", True, "metal", None, False),
        ("paper", True, "metal", None, False),
        ("uncertain", True, "metal", None, False),
        (None, True, "metal", None, False),
        ("plastic", False, "plastic", "P", False),
        ("metal", False, "paper", "K", True),
        ("paper", False, "paper", "K", False),
        ("uncertain", False, "paper", "K", False),
        (None, False, "paper", "K", False),
        ("other", False, "paper", "K", False),
    ],
)
def test_decide_rules(
    vision_label, metal_detected, expected_bin, expected_cmd, expected_mismatch
):
    res = decide(vision_label=vision_label, metal_detected=metal_detected)
    assert res.final_bin == expected_bin
    assert res.arduino_command == expected_cmd
    assert res.mismatch is expected_mismatch