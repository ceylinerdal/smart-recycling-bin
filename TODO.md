# TODO — week of 30 Nov – 6 Dec 2026 (vision)

Tick each box when done (`- [x]`) and add one line to the CLAUDE.md progress log.
Sunday success criteria: **own test ≥ 90 %**, **mock-bin live ≥ 18/20 right or `uncertain`**,
metal never a confident wrong label, latency < 1 s.

## Wed 2 Dec — mock bin + own dataset v1 (main day)

### A. Build the mock bin
- [ ] A1. Cardboard box, inside floor **plain and light** (white A3 paper / foam board, not mid-grey).
- [ ] A2. Lamp / LED fixed above, no moving shadows; note the position (photo) for Abla.
- [ ] A3. Camera fixed looking down (MacBook on a stand or USB webcam); it must not move later.
- [ ] A4. Check the camera index: `smartbin cameras` → put the index in `configs/local.yaml`.
- [ ] A5. `smartbin preview` → drag the ROI with the mouse so it covers **only the floor**
      (no box walls, no edge of the table, no face possible) → `s` saves it to `configs/local.yaml`.
- [ ] A6. `smartbin doctor` → face guard ON, camera ok.
- [ ] A7. `smartbin run --show` with the empty box: state stays grey (EMPTY), no TOO DARK.

### B. Collect items (real waste, clean and dry)
- [ ] B1. Paper ≥ 10 items: notebook sheet, A4, crumpled paper, newspaper, cardboard piece,
      paper cup, receipt, egg box piece, envelope, magazine page.
- [ ] B2. Plastic ≥ 10 items: **bottle caps (red, blue, white)**, clear bottle, matte bottle,
      yoghurt cup, food container, plastic bag, straw/cutlery, shampoo bottle.
- [ ] B3. Metal ≥ 10 items: **blue can**, other cans, **pink metal cup**, tin can, can lid,
      foil, bottle cap (metal), spoon/fork, aerosol cap.

### C. Capture own dataset v1
- [ ] C1. `smartbin capture` (saves to `data/raw/own/<class>/`). Start with the box **empty**,
      press `b` (learns the floor); press `b` again whenever the light changes (box empty).
      The yellow box = the item crop that is saved (same crop as live).
- [ ] C2. Press `n` **before every new item**; 5–8 photos per item (turn it, other side,
      different place on the floor, crumpled/flat). Hands out of the view for the photo.
- [ ] C3. ≥ 60 photos per class (paper, plastic, metal); count them:
      `find data/raw/own -name "*.jpg" | cut -d/ -f4 | sort | uniq -c`
- [ ] C4. Look through the photos; delete any with a face, a hand covering the item, or blur.
- [ ] C5. Baseline of the live model on the new photos (before retraining):
      `smartbin classify data/raw/own` → write down accuracy; the end of the output lists the
      items that fail (item number, wrong photos, label given).

### D. Retrain with own data
- [x] (2 Dec, instead of own photos) Drinking Waste (CC0) added; model `mobilenet_v3_large-20261202-2002`
      live (test 92.0 → 97.4 %, cans 75 → 99 %), plastic threshold 0.85. Own photos still needed for D3.
- [x] (2 Dec) TACO (CC BY 4.0) caps/lids added; model `mobilenet_v3_large-20261202-2038` live
      (plastic caps 52 → 86 %). Live check of the red cap still to do.
- [ ] D1. New manifest (own photos split 70/15/15 by item):
      `smartbin prepare data/external/trashnet/dataset-resized data/external/realwaste/realwaste-main/RealWaste data/raw/own`
- [ ] D2. Train 25 epochs (MobileNetV3-Large, `hands` augmentation are the defaults):
      `smartbin train --epochs 25 --out models/exp_own25`
- [ ] D3. Evaluate on own test items:
      `smartbin evaluate --checkpoint models/exp_own25/classifier.pt --source own`
      → target ≥ 90 %; also check the whole test set did not drop (old: 95.8 %).
- [ ] D4. If better: export it (parity check must pass), then make it live — the current
      live model is moved to `models/<its version>/` automatically:
      `smartbin export --checkpoint models/exp_own25/classifier.pt --out models/exp_own25/classifier.onnx`
      `smartbin promote models/exp_own25`
- [ ] D5. If paper is still the default mistake: raise `model.class_thresholds.paper`
      (0.80 → 0.85) and re-check how many correct papers become `uncertain`.
- [ ] D6. Quality gate: `ruff format`, `ruff check src tests`, `pyright src tests`, `pytest -q`.
- [ ] D7. Progress log line + commit.

## Thu 3 Dec — live test + integration

### E. Live test in the mock bin
- [ ] E1. Pick 20 items **not used in capture** (≈ 7 paper, 7 plastic, 6 metal, incl. caps).
- [ ] E2. (4 Dec: 7/20 done, `--resume` continues) `smartbin livetest --camera 1 --items 20`; drop each item, hands away, wait for the
      label, press its true class (`p` / `l` / `m`), take it out.
- [ ] E3. The table per item is written for you: `runtime/livetest/livetest_<time>.csv`
      (true class, label, confidence, latency, right / `uncertain` / wrong).
- [ ] E4. Target ≥ 18/20 right or `uncertain`, no metal → confident wrong label, latency < 1 s.
- [ ] E5. Tune trigger on the real floor if needed (`trigger.*` in `configs/local.yaml`):
      no double counts, no missed items.
- [ ] E6. Delete runtime photos after the test: `smartbin purge`.

### F. Backend with Tolgahan
- [ ] F1. Send him `docs/backend_contract.md` + `scripts/fake_backend.py`.
- [ ] F2. End-to-end: `smartbin run --tcp --port 5055` → his backend receives the JSON lines.
- [ ] F3. Confirm the sorting table in `docs/backend_contract.md` §3 (metal needs the sensor,
      plastic on vision alone, everything else → paper) and which option he uses (A / B / C).
- [ ] F4. Note what he decided in `docs/backend_contract.md` (version 3) and tell the team.

### G. GitHub
- [ ] G1. Create the GitHub repo (private or team), add teammates.
- [ ] G2. Check nothing private is committed (`git status`, no data/models/local config/photos).
- [x] G3. (README §1–2 + commands table cover it; team repo has it) README section "Running it (team)": setup Mac/Windows, `doctor`, `run --show`,
      `run --tcp`, where to get the model (Drive).
- [ ] G4. `git push`; ask one teammate to try the README on their computer.

### H. Decisions
- [x] H1. USB webcam decided (2026-12-02); buying checklist + mount/FOV table: `docs/webcam.md`
      (send it to Abla and to Eren & Zeynep for the bill of materials).
- [ ] H2. Arduino Uno vs STM32 — ask Gökdeniz.

## Fri 4 Dec — progress report (vision section)
Draft: `docs/progress_report_vision.md` (I4 live-test line to update after the 20 items).
- [x] I1. Architecture diagram (camera → FaceGuard → ROI → trigger → ONNX → JSON).
- [x] I2. Data: TrashNet, RealWaste, own dataset (counts per class, licences + citations).
- [x] I3. Training: MobileNetV3-Large, augmentations, MobileNetV3 vs EfficientNet-B0 table.
- [x] I4. Results: test accuracy per source, confusion matrix, latency, mock-bin live test.
- [x] I5. Failure analysis: "background → paper", hands, red cap → metal, and how each was fixed.
- [x] I6. KVKK measures (ROI, FaceGuard, no storage/cloud) + licences.
- [ ] I7. Send the draft to Ceylin.

## Sat 5 Dec — buffer
- [ ] J1. More photos of the items/classes that still fail → `prepare` → `train` → `evaluate`.
- [ ] J2. Re-run the 20-item live test with the new model.

## Sun 6 Dec — handover
- [ ] K1. Final numbers in the CLAUDE.md progress log and status table.
- [ ] K2. Data (`data/raw/own`) + models to the team Drive.
- [x] K3. (`docs/handover.md`) Handover note for 7–13 Dec: how to run, known problems, who to ask, what is next.
- [x] K4. (`docs/test_plan_vision.md`, send it) Test metrics list to Eren & Zeynep (accuracy per class, `uncertain` rate, latency).

## 7–13 Dec (away, light)
- [ ] L1. Collect more real waste items (caps, cans, mixed paper).
- [ ] L2. Talk to Abla: camera mount height, LED position, floor colour.
- [ ] L3. Read papers for the literature review (waste datasets, vision sorting bins).
