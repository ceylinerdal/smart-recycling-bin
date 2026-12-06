from pathlib import Path

from backend.storage import Storage


def test_storage_logging_metrics_and_csv(tmp_path: Path) -> None:
    db_file = tmp_path / "test.db"
    csv_file = tmp_path / "sorts.csv"
    storage = Storage(db_file)

    s1 = storage.log_sort(
        item_id=1,
        vision_label="plastic",
        confidence=0.93,
        probs={"paper": 0.04, "plastic": 0.93, "metal": 0.03},
        retakes=0,
        latency_ms=24.5,
        model_version="mobilenet_v3_large-20261202-2140",
        metal_detected=False,
        final_bin="plastic",
        reason="vision_plastic",
        mismatch=False,
    )
    storage.update_true_label(s1, "plastic")

    storage.log_sort(
        item_id=2,
        vision_label="metal",
        confidence=0.81,
        probs={"paper": 0.1, "plastic": 0.09, "metal": 0.81},
        retakes=1,
        latency_ms=41.0,
        model_version="mobilenet_v3_large-20261202-2140",
        metal_detected=False,
        final_bin="paper",
        reason="vision_metal_without_sensor",
        mismatch=True,
        true_label="paper",
    )

    storage.log_fill_level(20, 35, 50)
    metrics = storage.compute_metrics()
    assert metrics["total_sorts"] == 2
    assert metrics["accuracy"] == 1.0
    assert metrics["wrong_gate_rate"] == 0.0
    assert metrics["vision_metal_without_sensor"] == 1

    storage.export_sorts_csv(csv_file)
    lines = csv_file.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3
    storage.close()