# Smart Recycling Bin (P02)

**English** | [Türkçe](README.tr.md)

XXX497 Engineering Design, Istanbul Okan University. A bin that sorts waste into
**paper / plastic / metal**: a webcam photographs each item, a classifier on the laptop
labels it, an inductive sensor double-checks metal, an Arduino Uno opens the servo gates
and a dashboard shows each sort and the fill levels. SDG 12 (target 12.5).

## Computer vision (`computer_vision/`)

Classifies one image of the bin chamber as paper, plastic or metal (MobileNetV3-Large,
ONNX Runtime, ~5 ms on a laptop CPU). Setup, model files, data collection and training:
[`computer_vision/README.md`](computer_vision/README.md).

How the backend calls it (run from the repository root, e.g. `python -m backend.main`):
```python
import cv2
from computer_vision.classifier import classify

result = classify(cv2.imread("chamber.jpg"))   # BGR image of the chamber, or a file path
# {"label": "plastic", "confidence": 0.91, "scores": {"paper": 0.06, "plastic": 0.91, "metal": 0.03}}
```
The result is raw (no threshold); the backend makes the sorting decision.
Install: `pip install -r computer_vision/requirements.txt`; put `classifier.onnx` and
`classifier.json` from the team Drive into `computer_vision/models/`.

## Firmware (`firmware/`)

Arduino Uno sketches: four bench-test sketches (buzzer, ultrasonic, servo, metal sensor)
and `smartbin/smartbin.ino`, the real firmware that speaks the serial protocol the backend
expects (`SENSOR,METAL`, `DOLULUK,<m>,<p>,<k>` in percent; commands `P` / `K`).
Order of work, upload steps and the protocol table: [`firmware/README.md`](firmware/README.md).
