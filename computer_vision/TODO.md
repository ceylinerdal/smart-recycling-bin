# TODO — vision, until the presentation on 29 Dec 2026

Done so far: ONNX model (public test split 95.5 % top-1), live pipeline with face guard, item
trigger and early decision (~0.2 s per item), backend contract tested end to end with the
backend, report draft, handover note. Details: `docs/progress_report_vision.md`,
`docs/handover.md`.

Targets still to prove: **own test set ≥ 90 %**, **live test ≥ 18/20 distinct items right or
`uncertain`**, metal never a confident wrong label, < 1 s per item.

## Status (12 Dec)
| Target | State |
|---|---|
| Own dataset (≥ 60 photos per class, in the bin) | ❌ not started — biggest gap |
| Own test set ≥ 90 % | ❌ cannot be measured without own data |
| Live test ≥ 18/20 | 🟡 11/20 (10/11 safe) and 10/10 safe, but MacBook front camera with hand-held items — redo in the real bin |
| Metal never confidently wrong | 🟡 live OK; one crumpled can → paper 0.86 in a hand-held test (backend sensor override keeps it safe) |
| < 1 s per item | ✅ ~0.2 s from drop to message (vision side) |
| Trigger "item taken away at start-up" fix | 🟡 in the code and team repo (237b01e), not yet tried live |
| Team repo | ✅ up to date (vision 04e3b64); team UI `ui/` (bc90e47) reads only `item_id` + `timestamp` from `runtime/results.jsonl` — compatible, keep that file and those fields |

## Week 1 — 8–13 Dec (developer away, little computer time)
- [x] Model `classifier.onnx` to the team Drive (17 Dec; no README link — the team looks in Drive).
- [ ] Collect real waste: ~20 distinct items per class (list in the handover note), clean and dry;
      split into pile A (capture/train) and pile B (live test only).
- [x] Talked with Abla (17 Dec): a USB webcam will be bought; once the bin body is finished it is
      mounted and the whole thing is tested together.
- [ ] With Abla when mounting: camera height, LED position, **light, rigid** plain floor (a soft
      cover moves and fires the trigger), metal sensor **after** the camera (`docs/webcam.md`).
- [ ] With Eren & Zeynep: USB webcam in the bill of materials (`docs/webcam.md`).
- [ ] Ask Ceylin: deadline of the final report (presentation is on **29 Dec**).

## Week 2 — 14–20 Dec (main work)
- [ ] **Smoke test as early as possible (target 15–16 Dec):** whole team, one laptop, webcam +
      backend + Arduino + UI together; drop items, gate opens, UI shows the bin. Accuracy does
      not matter yet: the goal is to see the whole chain work once.
- [ ] Bin (or mock bin) with top-down webcam + fixed LED; empty bin → `smartbin roi --auto` → check in `smartbin preview` (`docs/roi_setup.md`) → ROI on the floor
      only → `s` (or `smartbin roi X Y W H`).
- [ ] Empty-bin check: start empty, wait 30 s, no result expected; then start with an item lying
      there, take it away → no result (live check of the 9 Dec trigger fix).
- [ ] `smartbin capture` with pile A: ≥ 60 photos per class in the bin (3–4 angles per item,
      `n` per item, hands out of the photo).
- [ ] `smartbin prepare` → `train` → `evaluate --source own` → `export` → `promote`.
- [ ] `smartbin livetest --items 20` with pile B: 20 **distinct**, named items; `smartbin purge` after.
- [ ] Final numbers into the report, handover note and test plan; send to the team repo.

## Week 3 — 21–26 Dec (system tests + report)
- [ ] Only if needed: more photos of the classes that still fail, retrain, re-test.
- [ ] Full system test with backend + Arduino (Tolgahan, Gökdeniz, Ceylin), 2–3 runs: we measure
      the vision side only; `sensor_wait_seconds` is the backend's setting (suggest, do not change).
- [ ] Final report section.
- [ ] **26 Dec: code freeze** — after this only bug fixes; final model in the team Drive.

## 27–29 Dec (rehearsal + presentation)
- [ ] Final rehearsal of the full system on the demo laptop (model files, `smartbin doctor` ok).
- [ ] Jury: 5-minute explanation of the vision subsystem + likely questions; everyone must be
      able to explain the whole system.
- [ ] **29 Dec: presentation.**

## Decided / out of scope
- No 4th class (`other`): glass and food go to the paper bin; "future work" in the report.
- Cartons, drink cartons included, are paper (17 Dec; TACO Carton crops → paper); paper cups stay out; classes stay paper / plastic / metal.
- Laptop runs vision; no Raspberry Pi. Model stays MobileNetV3-Large.
- Vision works only in `computer_vision/`; teammates' folders (backend, firmware, ui) are
  reviewed, never changed.
