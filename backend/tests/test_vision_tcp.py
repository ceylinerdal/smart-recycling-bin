import json
import logging
import socket
import time

import pytest

from backend.tests.test_controller import make, sorts
from backend.vision_tcp import VisionTcpServer, parse_message

# The example message from computer_vision/docs/backend_contract.md §1.
CONTRACT_EXAMPLE = {
    "item_id": 7,
    "label": "plastic",
    "confidence": 0.91,
    "probs": {"paper": 0.06, "plastic": 0.91, "metal": 0.03},
    "retakes": 0,
    "latency_ms": 180.0,
    "model_version": "mobilenet_v3_large-20261201-1819",
    "timestamp": "2026-12-01T15:30:17.709+00:00",
}


def test_parse_contract_example():
    r = parse_message(json.dumps(CONTRACT_EXAMPLE))
    assert (r.item_id, r.label, r.confidence, r.retakes) == (7, "plastic", 0.91, 0)
    assert r.probs["metal"] == 0.03 and r.latency_ms == 180.0
    assert r.timestamp == "2026-12-01T15:30:17.709+00:00"


def test_parse_optional_fields_missing():
    r = parse_message('{"item_id": 1, "label": "uncertain", "confidence": 0.5}')
    assert r.probs is None and r.latency_ms is None and r.timestamp is None


@pytest.mark.parametrize(
    "line",
    [
        "not json",
        "[1, 2]",
        '{"label": "paper", "confidence": 0.9}',
        '{"item_id": "7", "label": "paper", "confidence": 0.9}',
        '{"item_id": 7, "label": "paper"}',
        '{"item_id": 7, "label": "paper", "confidence": "high"}',
        '{"item_id": 7, "label": "paper", "confidence": 0.9, "probs": [0.9]}',
    ],
)
def test_parse_rejects_bad_messages(line):
    with pytest.raises(ValueError):
        parse_message(line)


def locked_sorts(storage):
    with storage._lock:  # the server thread writes through the same connection
        return sorts(storage)


def test_tcp_results_are_sorted_and_logged(tmp_path):
    controller, storage, link = make(tmp_path)
    server = VisionTcpServer("127.0.0.1", 0, controller.handle_vision_result, logging.getLogger("t"))
    server.start_background()
    try:
        port = server.server_address[1]
        paper = dict(CONTRACT_EXAMPLE, item_id=8, label="paper", confidence=0.9,
                     probs={"paper": 0.9, "plastic": 0.05, "metal": 0.05})
        with socket.create_connection(("127.0.0.1", port)) as s:
            s.sendall((json.dumps(CONTRACT_EXAMPLE) + "\n").encode())
            s.sendall(b"garbage line\n")  # ignored, the connection stays usable
            s.sendall((json.dumps(paper) + "\n").encode())
        deadline = time.monotonic() + 3
        while len(locked_sorts(storage)) < 2 and time.monotonic() < deadline:
            time.sleep(0.05)
        rows = locked_sorts(storage)
        assert [(r["item_id"], r["final_bin"]) for r in rows] == [(7, "plastic"), (8, "paper")]
        assert link.sent == ["P", "K"]
        assert rows[0]["timestamp"] == CONTRACT_EXAMPLE["timestamp"]
        assert rows[0]["response_ms"] >= 180.0
    finally:
        server.shutdown()
        server.server_close()
