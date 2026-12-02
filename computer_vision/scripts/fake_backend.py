"""Stand-in for the backend: receive vision results over TCP and check them against the contract.

Standard library only, so it runs without installing this project:

    python3 scripts/fake_backend.py                     # listen on 127.0.0.1:5055
    python3 scripts/fake_backend.py --sensor metal      # pretend the metal sensor fired
    smartbin run --tcp --port 5055                      # in another terminal (vision side)

Every line is validated (docs/backend_contract.md) and printed with the decision the
suggested rules would take. Exit with Ctrl+C.
"""

from __future__ import annotations

import argparse
import json
import math
import socket

CLASSES = ("paper", "plastic", "metal")
UNCERTAIN = "uncertain"
FIELDS = {
    "item_id": int,
    "label": str,
    "confidence": (int, float),
    "probs": dict,
    "retakes": int,
    "latency_ms": (int, float),
    "model_version": str,
    "timestamp": str,
}


def validate(msg: dict, classes: tuple[str, ...] = CLASSES) -> list[str]:
    """Contract problems in one result (empty list = valid)."""
    errors = []
    for key, kind in FIELDS.items():
        if key not in msg:
            errors.append(f"missing field '{key}'")
        elif isinstance(msg[key], bool) or not isinstance(msg[key], kind):
            errors.append(f"'{key}' has type {type(msg[key]).__name__}")
    extra = set(msg) - set(FIELDS)
    if extra:
        errors.append(f"unexpected field(s) {sorted(extra)} (an image must never be sent)")
    if errors:
        return errors
    if msg["label"] not in (*classes, UNCERTAIN):
        errors.append(f"label '{msg['label']}' is not one of {(*classes, UNCERTAIN)}")
    if set(msg["probs"]) != set(classes):
        errors.append(f"probs keys {sorted(msg['probs'])} != classes {sorted(classes)}")
    elif not math.isclose(sum(msg["probs"].values()), 1.0, abs_tol=0.01):
        errors.append(f"probs sum to {sum(msg['probs'].values()):.3f}, not 1")
    if not 0.0 <= msg["confidence"] <= 1.0:
        errors.append("confidence outside 0..1")
    elif msg["probs"] and not math.isclose(
        msg["confidence"], max(msg["probs"].values()), abs_tol=1e-3
    ):
        errors.append("confidence is not the highest class probability")
    return errors


def decide(msg: dict, sensor: str = "none") -> str:
    """Sorting rule of the project (docs/backend_contract.md section 3): the metal gate needs
    the metal sensor, the plastic gate opens on vision alone, everything else -> paper."""
    if sensor == "metal":
        return "metal (sensor)"
    if msg["label"] == "plastic":
        return "plastic (vision)"
    if msg["label"] == "metal":
        return "paper (default - vision says metal but the sensor does not; log it)"
    if msg["label"] == UNCERTAIN:
        return "paper (default - vision uncertain)"
    return f"paper ({msg['label']})"


def serve(host: str, port: int, sensor: str) -> None:
    with socket.create_server((host, port)) as server:
        print(f"fake backend listening on {host}:{port} (sensor={sensor}) - Ctrl+C to stop")
        while True:
            conn, addr = server.accept()
            print(f"vision connected from {addr[0]}:{addr[1]}")
            with conn, conn.makefile("r", encoding="utf-8") as lines:
                for line in lines:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        msg = json.loads(line)
                    except json.JSONDecodeError as e:
                        print(f"  INVALID JSON: {e}: {line[:80]}")
                        continue
                    errors = validate(msg)
                    if errors:
                        print(f"  INVALID item {msg.get('item_id')}: {'; '.join(errors)}")
                        continue
                    print(
                        f"  item {msg['item_id']:>4}  {msg['label']:9s} {msg['confidence']:.2f}"
                        f"  retakes {msg['retakes']}  {msg['latency_ms']:.0f} ms"
                        f"  -> {decide(msg, sensor)}"
                    )
            print("vision disconnected, waiting for a new connection")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=5055)
    p.add_argument("--sensor", choices=["none", "metal"], default="none")
    a = p.parse_args()
    try:
        serve(a.host, a.port, a.sensor)
    except KeyboardInterrupt:
        print("\nstopped")


if __name__ == "__main__":
    main()
