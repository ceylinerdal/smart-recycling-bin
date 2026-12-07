# Smart Recycling Bin (P02)

**English** | [Türkçe](README.tr.md)

XXX497 Engineering Design, Istanbul Okan University. A bin that sorts waste into
**paper / plastic / metal**: a webcam photographs each item, a classifier on the laptop
labels it, an inductive sensor double-checks metal, an Arduino Uno opens the servo gates
and a dashboard shows each sort and the fill levels. SDG 12 (target 12.5).

## Computer vision (`computer_vision/`)

Watches the bin chamber, finds each dropped item and labels it paper, plastic or metal
(MobileNetV3-Large, ONNX Runtime). An item seen -> one JSON message in about 0.2 s; a face in
view is never processed (KVKK). Setup, model files, data collection and training:
[`computer_vision/README.md`](computer_vision/README.md).

**How the backend uses it:** `backend/main.py` runs the live vision pipeline in the same
program (camera, face guard, item trigger, classifier) and gets one result per item:
```python
import computer_vision.classifier  # sets the model / config paths
from smartbin_vision import CallbackSink, build_pipeline

pipe = build_pipeline(sink=CallbackSink(handle_result))   # handle_result(result) per item
pipe.run()
# result.label: "paper" / "plastic" / "metal" / "uncertain", plus confidence, probs, latency_ms ...
```
Run it from the repository root: `python -m backend.main` (camera), or
`python -m backend.main --folder <images>` to test without a camera. `uncertain` means the
vision is not sure; the backend then uses the metal sensor / default rule. Message format
and rules: [`computer_vision/docs/backend_contract.md`](computer_vision/docs/backend_contract.md).

Only one photo, no camera? `from computer_vision.classifier import classify` ->
`classify("photo.jpg")` gives the raw top class (no threshold, no face guard).

Install: `pip install -r computer_vision/requirements.txt`; put `classifier.onnx` from the
team Drive into `computer_vision/models/` (too big for git; `classifier.json` is already there).

## Firmware (`firmware/`)

Arduino Uno sketches: four bench-test sketches (buzzer, ultrasonic, servo, metal sensor)
and `smartbin/smartbin.ino`, the real firmware that speaks the serial protocol the backend
expects (`SENSOR,METAL`, `DOLULUK,<m>,<p>,<k>` in percent; commands `P` / `K`).
Order of work, upload steps and the protocol table: [`firmware/README.md`](firmware/README.md).
