# Vision → backend contract

Between the vision subsystem (`computer_vision/` in the team repo, owner: Berkay) and the
backend (owner: Tolgahan). **Do not change a field without telling the other side.**
Version of this document: 2 (2026-12-02) — added §2 option C (`classify()`) and the sorting
rule from the project design (§3).

## 1. What vision sends

One JSON object per item that falls into the chamber. Nothing else leaves the vision
subsystem: **never an image**, never personal data.

```json
{"item_id": 7, "label": "plastic", "confidence": 0.91,
 "probs": {"paper": 0.06, "plastic": 0.91, "metal": 0.03},
 "retakes": 0, "latency_ms": 180.0, "model_version": "mobilenet_v3_large-20261201-1819",
 "timestamp": "2026-12-01T15:30:17.709+00:00"}
```

| Field | Type | Meaning |
|---|---|---|
| `item_id` | int | Counts up from 1, one per item. Continues after a restart (vision keeps a local log). |
| `label` | str | `paper`, `plastic`, `metal`, or **`uncertain`** (see §3). |
| `confidence` | float 0–1 | The **highest** class probability, also when `label` is `uncertain`. |
| `probs` | object | Probability per class, keys = the classes, sum = 1. |
| `retakes` | int | Extra photos taken because the first one was not confident (0–2). |
| `latency_ms` | float | Item detected → result ready, in milliseconds (typically 5–70 ms). |
| `model_version` | str | Which model produced it (`<architecture>-<yyyymmdd-hhmm>`). Log it. |
| `timestamp` | str | ISO 8601, **UTC**, milliseconds. |

If the team adds a 4th class (`other`), it will appear in `label` and as a key in `probs`;
nothing else changes. Code on the backend side should read the class list from `probs`.

## 2. How it is delivered

**Option A — same Python program, vision runs the camera (recommended):**
```python
import computer_vision.classifier  # noqa: F401  (makes smartbin_vision importable from the team repo root)
from smartbin_vision import build_pipeline, CallbackSink

def handle(result):              # result is a ClassificationResult (fields as above)
    print(result.label, result.confidence)

pipe = build_pipeline(sink=CallbackSink(handle))
pipe.run()
```

**Option B — separate program over TCP (JSON lines):**
- The **backend is the server**: it listens on `127.0.0.1:5055` (port is configurable).
- Vision connects as a client: `smartbin run --tcp --port 5055`.
- One UTF-8 JSON object per line, terminated by `\n`.
- Vision connects when the first item arrives and reconnects if the backend restarts.
  **If the backend is down, vision tries twice and then drops that result** (it is still
  in vision's local log, `runtime/results.jsonl`). Results are not queued.

**Option C — the backend has its own image and only wants a label:**
```python
from computer_vision.classifier import classify

classify(chamber_bgr)   # or a file path
# {"label": "plastic", "confidence": 0.91, "scores": {"paper": 0.06, "plastic": 0.91, "metal": 0.03}}
```
Differences to A/B, on purpose: the raw model output only (averaged over 4 views of the
image when `model.tta` is on, the default — same as A/B) — `scores` (= `probs`), **no
`uncertain`, no threshold, no retakes, no `item_id`**; the backend applies its own threshold
(use 0.70, 0.80 for paper and 0.90 for plastic, to match A/B). There is **no face guard and no trigger** in
this path: pass only an image of the chamber (ROI crop), never a camera frame that can show
a person (KVKK). Options A/B do all of that for you, so prefer them.

## 3. `uncertain` and the suggested decision rules

Vision says `uncertain` when the highest probability is below **0.70** even after up to 2
retakes. A single class can be asked to be surer (`model.class_thresholds`, e.g.
`{paper: 0.80, plastic: 0.90}`, the current default): "paper" is the model's typical wrong answer,
and a wrong "plastic" is the only vision mistake that opens a gate on its own; the threshold in use
is not part of the message, only the result is. Measured today: empty surfaces and objects that fit no class (e.g. a phone
charger) come out as `uncertain`.

Sorting rule from the project design (2026-12-02): *the plastic gate opens on the camera
result alone, the metal gate needs the metal sensor, everything else falls into the paper
bin.* As a table for the backend (Tolgahan confirms):

| Metal sensor | Vision `label` | Bin | Why |
|---|---|---|---|
| metal | anything | **metal** | The inductive sensor does not care about paint; vision missed a blue can and a pink metal cup in earlier tests. |
| no metal | `plastic` | **plastic** | Only vision can see plastic. |
| no metal | `metal` | **paper** (default) | Metal needs the sensor; log it — vision and sensor disagree. |
| no metal | `paper` / `uncertain` | **paper** (default) | Paper is the default bin. |

Consequences for vision: a wrong `plastic` is the only vision mistake that puts an item in
a wrong gate on its own, so the live test also reports how often a non-plastic item became
`plastic`. `uncertain` is always safe (default bin).

## 4. Cases where vision sends nothing

- **A face reaches the camera's region of interest** (KVKK guard): those frames are dropped
  and never classified or stored. An item with a printed face on it (magazine, book cover)
  may therefore never produce a result. **Open question:** if the backend knows an item is
  in the chamber (gate/sensor) but gets no result within N seconds, it should treat it as
  `uncertain`. Vision could also send an image-free `uncertain` after N seconds blocked —
  this would be a contract change, to agree on first.
- **Some objects look like a face to the guard:** in the Drinking Waste photos, 6 of 2,628
  items (plastic milk jugs with a handle, a can opening) were flagged. Such an item can be
  held back by the guard like a real face (same open question as above).
- The camera cannot be opened → `smartbin run` stops with an error (no messages).

## 5. Testing the backend without the vision team

```
python3 scripts/fake_backend.py                    # stand-in backend: validates and prints
python3 scripts/fake_backend.py --sensor metal     # same, with the metal sensor "on"
smartbin run --tcp --port 5055 --folder <images>   # vision without a camera
```
`scripts/fake_backend.py` uses only the Python standard library; copy it as a starting point
or use its `validate()` function to check messages in the real backend.
