# TODO — vision, until the presentation on 29 Dec 2026

Done so far: ONNX model (public test split 95.5 % top-1), live pipeline with face guard, item
trigger and early decision (~0.2 s per item), backend contract tested end to end with the
backend, report draft, handover note. Details: `docs/progress_report_vision.md`,
`docs/handover.md`.

Targets still to prove: **own test set ≥ 90 %**, **live test ≥ 18/20 distinct items right or
`uncertain`**, metal never a confident wrong label, < 1 s per item.

## Status (17 Dec)
| Target | State |
|---|---|
| Own dataset | 🟡 v1 in git: `data/own_dataset/`, 49 phone photos of 10 items (metal 4, paper 4, plastic 2); developer: enough for now. In-bin photos once the bin exists |
| Own test set ≥ 90 % | 🟡 live model on all 49 own photos: 45/49 (91.8 %, raw top-1; none of them in training yet); plastic has only 2 items |
| Live test ≥ 18/20 | 🟡 11/20 (10/11 safe) and 10/10 safe, MacBook camera with hand-held items — redo in the real bin |
| Metal never confidently wrong | 🟡 live OK; carton model: metal → plastic 2 / 1,328 test images (was 6) |
| < 1 s per item | ✅ ~0.2 s from drop to message (vision side); 19–154 ms backend response in the full-system test |
| Full system without the mechanism | ✅ 17 Dec: backend `--tcp --with-ui` + fake Arduino + camera: 15/15 messages, UI + dashboard live; 3 empty-view captures from hand-held use (check in the bin) |
| Live model | ✅ carton model `-20261217-1946`, plastic threshold 0.85; `.onnx` on the team Drive |
| ROI | ✅ `smartbin roi --auto` (find the empty-bin floor once at set-up), `docs/roi_setup.md` |
| Team repo | ✅ up to date; backend, UI, dashboard checked compatible on 17 Dec |

## Week 1 — 8–13 Dec (developer away, little computer time)
- [x] Model `classifier.onnx` to the team Drive (17 Dec, carton model -1946 too; no README link — the team looks in Drive).
- [x] Real items collected and photographed (17 Dec, 10 items, `data/own_dataset/`); keep 2–3 other
      items unphotographed for the live test (pile B).
- [x] Talked with Abla (17 Dec): a USB webcam will be bought; once the bin body is finished it is
      mounted and the whole thing is tested together.
- [ ] With Abla when mounting: camera height, LED position, **rigid, matte brown kraft-cardboard** floor, not white (a soft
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
