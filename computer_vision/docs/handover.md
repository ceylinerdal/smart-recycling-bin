# Handover note — vision subsystem, 7–13 Dec 2026

The vision owner has little computer time this week. This note says what works, how to run
it, what is open, and who does what meanwhile.

## 1. What works today

- Live pipeline on a laptop: camera → face guard → ROI → item trigger → classifier (ONNX)
  → one JSON message per item (paper / plastic / metal / `uncertain`).
- Live model `mobilenet_v3_large-20261202-2140`: 95.5 % on the public test split; mock-bin
  live test 10/11 right or `uncertain` (11 of 20 items); ~20 ms per item.
- Backend contract + fake backend for testing without vision (`docs/backend_contract.md`,
  `scripts/fake_backend.py`).
- Code is in the team repository as `computer_vision/`; setup in `README.md` / `README.tr.md`.

## 2. How to run it (team)

```
smartbin doctor
smartbin cameras
smartbin run --show
smartbin run --tcp --port 5055
python scripts/fake_backend.py
```
Or from Python in the team repo: `from computer_vision.classifier import classify`.
The model files (`models/classifier.onnx` + `models/classifier.json`) are not in git —
ask the vision owner for the Drive link.

## 3. Known problems

| Problem | Effect | Workaround |
|---|---|---|
| MacBook front camera sees faces when someone leans over the box | face guard pauses sorting | drop items from the side; real fix = top-down USB webcam (`docs/webcam.md`) |
| Metal → confident `plastic` on outdoor litter photos (7 / 2,584 val+test) | wrong gate if vision alone decides | **backend: metal sensor always wins** (contract §3); raising the plastic threshold does not help (0.95 → only 40 % of plastics sorted) |
| Thin / clear plastic can look like paper | goes to paper bin | own bin photos (open) |
| `uncertain` rate 36 % in the mock-bin test (target ≤ 25 %; 11 items) | more items go to the metal sensor / default rule | not a wrong gate; own bin photos + retrain should raise confidence — do not lower the thresholds before that |
| Not yet measured on our own bin photos | the ≥ 90 % target is unproven | own dataset v1 (open) |

## 4. Open items and owners

| Item | Owner | Needs |
|---|---|---|
| Own dataset v1 (≥ 60 photos/class in the bin) + retrain + `evaluate --source own` | vision | mock bin or real bin, items |
| Finish mock-bin live test (11 → 20 items, mostly paper + metal) | vision | more test items (collect real waste 7–13 Dec) |
| USB webcam purchase + top mount + LED position | Abla (mechanical), BOM: Eren & Zeynep | `docs/webcam.md` |
| End-to-end TCP test, confirm "metal sensor wins" rule | Tolgahan + vision | backend running |
| Arduino Uno serial commands | Gökdeniz | backend decision format |
| Test plan metrics for vision | Eren & Zeynep | `docs/test_plan_vision.md` |
| Compute platform | decided 5 Dec | laptop, no Raspberry Pi (`docs/compute_platform.md`) |
| 4th class `other` (glass / food)? | team | decision; vision can add a class and retrain in ~1 day |

## 5. What the vision owner does this week (no computer needed)

- Collect real waste items for own photos: bottle caps (plastic + metal), crushed cans,
  clear and matte plastics, crumpled paper, cardboard.
- Agree with Abla: camera height, LED position, floor: plain matte brown kraft cardboard, rigid, taped at the edges (`docs/webcam.md` §3).
- Read papers for the literature review (waste datasets, vision sorting bins).

## 6. Who to ask

Vision code / model: vision owner (Berkay). Backend message format: Tolgahan.
Camera mount: Abla. Serial / Arduino: Gökdeniz. Reports and dates: Ceylin.
