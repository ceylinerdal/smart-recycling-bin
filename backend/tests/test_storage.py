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

def test_old_database_gets_the_response_ms_column(tmp_path: Path) -> None:
    import sqlite3

    db = tmp_path / "old.db"
    conn = sqlite3.connect(db)
    conn.execute(
        "CREATE TABLE sorts (id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp TEXT NOT NULL,"
        " item_id INTEGER, vision_label TEXT, confidence REAL, probs_json TEXT,"
        " retakes INTEGER, latency_ms REAL, model_version TEXT,"
        " metal_detected INTEGER NOT NULL, final_bin TEXT NOT NULL, reason TEXT NOT NULL,"
        " mismatch INTEGER NOT NULL, true_label TEXT)"
    )
    conn.execute(
        "INSERT INTO sorts (timestamp, metal_detected, final_bin, reason, mismatch)"
        " VALUES ('2026-12-01T10:00:00.000+00:00', 0, 'paper', 'vision_paper', 0)"
    )
    conn.commit()
    conn.close()

    storage = Storage(db)  # adds the column, keeps the old row
    storage.log_sort(
        item_id=2, vision_label="plastic", confidence=0.95, probs=None, retakes=0,
        latency_ms=20.0, model_version="x", metal_detected=False, final_bin="plastic",
        reason="vision_plastic", mismatch=False, response_ms=1200.0,
    )
    metrics = storage.compute_metrics()
    assert metrics["total_sorts"] == 2
    assert metrics["response_ms_median"] == 1200.0  # the old row has none and is skipped
    storage.close()


def test_two_threads_writing_at_once_lose_nothing(tmp_path: Path) -> None:
    import threading

    storage = Storage(tmp_path / "threads.db")
    errors = []

    def fills() -> None:  # like the serial thread
        for _ in range(300):
            try:
                storage.log_fill_level(1, 2, 3)
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

    def sorts() -> None:  # like the vision thread
        for i in range(300):
            try:
                storage.log_sort(
                    item_id=i, vision_label="paper", confidence=0.9, probs=None, retakes=0,
                    latency_ms=1.0, model_version="m", metal_detected=False,
                    final_bin="paper", reason="vision_paper", mismatch=False,
                )
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

    threads = [threading.Thread(target=fills), threading.Thread(target=sorts)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []
    counts = storage.conn.execute(
        "SELECT (SELECT COUNT(*) FROM sorts), (SELECT COUNT(*) FROM fill_levels)"
    ).fetchone()
    assert tuple(counts) == (300, 300)
    storage.close()
