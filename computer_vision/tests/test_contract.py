"""Vision results reach a TCP backend and match docs/backend_contract.md."""

import importlib.util
import json
import socket
import threading
from pathlib import Path
from typing import Any

from smartbin_vision.output import TcpJsonSink
from smartbin_vision.types import UNCERTAIN, ClassificationResult

_spec = importlib.util.spec_from_file_location(
    "fake_backend", Path(__file__).parents[1] / "scripts" / "fake_backend.py"
)
assert _spec is not None and _spec.loader is not None
fake_backend = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fake_backend)


def _result(**kw) -> ClassificationResult:
    base: dict[str, Any] = dict(
        item_id=3,
        label="metal",
        confidence=0.88,
        probs={"paper": 0.09, "plastic": 0.03, "metal": 0.88},
        retakes=0,
        latency_ms=6.9,
        model_version="test",
    )
    base.update(kw)
    return ClassificationResult(**base)


def test_result_json_passes_contract_validation():
    assert fake_backend.validate(json.loads(_result().to_json())) == []
    uncertain = _result(
        label=UNCERTAIN, confidence=0.58, probs={"paper": 0.39, "plastic": 0.03, "metal": 0.58}
    )
    assert fake_backend.validate(json.loads(uncertain.to_json())) == []


def test_validation_catches_broken_messages():
    msg = json.loads(_result().to_json())
    assert fake_backend.validate({**msg, "image": "..."})  # an image must never be sent
    assert fake_backend.validate({**msg, "label": "glass"})
    assert fake_backend.validate({**msg, "confidence": 0.5})  # not the top probability
    assert fake_backend.validate({k: v for k, v in msg.items() if k != "timestamp"})


def test_metal_sensor_overrides_vision():
    paper = json.loads(_result(label="paper", confidence=0.9).to_json())
    assert fake_backend.decide(paper, sensor="metal").startswith("metal")
    assert fake_backend.decide(paper, sensor="none").startswith("paper")


def test_sorting_table_plastic_on_vision_metal_needs_sensor_rest_paper():
    def msg(label):
        return json.loads(_result(label=label, confidence=0.9).to_json())

    assert fake_backend.decide(msg("plastic")).startswith("plastic")
    assert fake_backend.decide(msg("metal")).startswith("paper")  # no sensor -> default bin
    assert fake_backend.decide(msg("metal"), sensor="metal").startswith("metal")
    assert fake_backend.decide(msg("uncertain")).startswith("paper")
    assert fake_backend.decide(msg("plastic"), sensor="metal").startswith("metal")


def test_tcp_sink_delivers_one_json_line_per_result():
    server = socket.create_server(("127.0.0.1", 0))
    port = server.getsockname()[1]
    received: list[str] = []

    def accept():
        conn, _ = server.accept()
        with conn, conn.makefile("r", encoding="utf-8") as lines:
            received.extend(line.strip() for line in lines)

    t = threading.Thread(target=accept, daemon=True)
    t.start()
    sink = TcpJsonSink("127.0.0.1", port)
    sink.send(_result(item_id=1))
    sink.send(
        _result(item_id=2, label="paper", probs={"paper": 0.88, "plastic": 0.03, "metal": 0.09})
    )
    sink.close()
    t.join(timeout=5)
    server.close()
    msgs = [json.loads(r) for r in received]
    assert [m["item_id"] for m in msgs] == [1, 2]
    assert all(fake_backend.validate(m) == [] for m in msgs)


def test_tcp_sink_loses_nothing_when_the_backend_restarts():
    def backend_run(server, received, n):
        conn, _ = server.accept()
        with conn, conn.makefile("r", encoding="utf-8") as lines:
            received.extend(json.loads(next(lines))["item_id"] for _ in range(n))

    server = socket.create_server(("127.0.0.1", 0))
    sink = TcpJsonSink("127.0.0.1", server.getsockname()[1])
    received: list[int] = []
    for ids in ([1], [2, 3]):  # the first connection is closed after item 1
        t = threading.Thread(target=backend_run, args=(server, received, len(ids)), daemon=True)
        t.start()
        for i in ids:
            sink.send(_result(item_id=i))
        t.join(timeout=5)
    sink.close()
    server.close()
    assert received == [1, 2, 3]


def test_result_json_has_no_image():
    r = ClassificationResult(
        item_id=1,
        label="metal",
        confidence=0.9,
        probs={"paper": 0.05, "plastic": 0.05, "metal": 0.9},
    )
    data = json.loads(r.to_json())
    assert data["label"] == "metal" and "image" not in data
