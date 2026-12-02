# CLAUDE.md — smart-bin-vision

Context for any Claude session (Claude Code, chat) working on this repo.
**Talk to the developer in Turkish.** Code, comments, commit messages and docs stay in English.

## Project
- Course: XXX497 Engineering Design, Istanbul Okan University, Fall 2026–2027.
- Project: **P02 Smart Recycling Bin** — sorts waste into **paper / plastic / metal**.
  Webcam on top photographs each item → laptop classifies it → microcontroller opens a
  servo gate. An inductive metal sensor gives a second check for metal. A dashboard shows
  each sort and bin fill levels. SDG 12 (target 12.5), secondary SDG 11.
- This repo is **only the vision & classification subsystem**.

## Team split (who owns what)
| Member | Subsystem |
|---|---|
| Berkay (repo owner) | **Vision & classification — this repo, fully owned** |
| Ceylin (group leader) | Reports, Gantt, coordination; supports vision when Berkay is stuck; Berkay helps her on embedded |
| Tolgahan | Backend: joins vision result + sensor readings into one decision, logs, feeds dashboard |
| Gökdeniz | Electronics, microcontroller code, serial link to laptop |
| Abla | Mechanical: body, slope, gates, **top camera mount** |
| Furkan, Moustafa | Dashboard UI |
| Eren, Zeynep | Requirements, test plan, accuracy statistics, bill of materials |

Microcontroller: **Arduino Uno** (decided; backend sends it commands over serial).
Team repository: github.com/ceylinerdal/smart-recycling-bin — this repo goes in as `computer_vision/`
(git subtree, branch `integration`).

## Architecture
```
camera ─► FaceGuard ─► crop_roi ─► ItemTrigger ─► classifier (ONNX) ─► confidence/retake ─► ClassificationResult ─► sink
```
- `classifier.py` + `__init__.py` at the repo root: thin entry point for the team repo,
  `from computer_vision.classifier import classify` → raw `{"label", "confidence", "scores"}` (no
  threshold); paths resolved from the file location. Do not put logic there.
- `src/smartbin_vision/` — package (`pip install -e ".[dev,infer,train]"`), CLI entry `smartbin`.
- `platform.py` holds every Windows/macOS difference. `io_utils.py` = image I/O safe for
  non-ASCII paths (Windows). `training/` = prepare, data, models, train, evaluate, export.
- Training: PyTorch, transfer learning (MobileNetV3-Large default; small / EfficientNet-B0
  optional), 2 phases (frozen backbone warm-up, then fine-tune), class-weighted loss,
  early stopping. Inference: **ONNX Runtime** (no torch at run time; Raspberry Pi ready).
- Preprocessing constants live in `preprocess.py` and are shared by training and inference.
- Settings: package `default.yaml` → `configs/local.yaml` (per machine, git-ignored) → `--config`.

## Contract with the backend (do not change without telling Tolgahan)
One JSON object per item (`types.ClassificationResult`), **never contains an image**:
```json
{"item_id": 7, "label": "plastic", "confidence": 0.91,
 "probs": {"paper": 0.06, "plastic": 0.91, "metal": 0.03},
 "retakes": 0, "latency_ms": 180, "model_version": "mobilenet_v3_large-20261203-1410",
 "timestamp": "2026-12-03T11:10:42.120+00:00"}
```
`label == "uncertain"` when confidence < threshold (0.70) after ≤2 retakes → backend falls
back to the metal sensor / default rule. Transport: `CallbackSink` (same process) or
`smartbin run --tcp --port 5055` (JSON lines).

## Rules
- **KVKK (Law 6698):** the subsystem must not process personal data. ROI crop first;
  FaceGuard (YuNet, threshold 0.8) drops any frame where a face reaches the ROI (+25 % box margin,
  +15-frame grace window); no audio/video; runtime
  images deleted after `retention_days`; no cloud APIs. See `docs/privacy.md`.
- **Licences:** OpenCV (Apache-2.0, pinned `<5` because 5.x dropped the Haar fallback),
  YuNet face model (MIT, bundled in `src/smartbin_vision/assets/`),
  PyTorch/torchvision (BSD), ONNX Runtime (MIT), TrashNet (MIT, cite github.com/garythung/trashnet),
  RealWaste (zip README: CC BY-NC-SA 4.0 — non-commercial, share-alike; UCI page says CC BY 4.0;
  we follow the stricter; cite doi:10.24432/C5SS4G; in `data/external/realwaste/`),
  Drinking Waste (CC0 1.0, Kaggle arkadiyhacks/drinking-waste-classification, Dataset Ninja copy;
  cans → metal, PET/HDPE → plastic, glass skipped; in `data/external/drinking_waste/`),
  TACO (Zenodo v1.0 CC BY 4.0, cite arXiv:2003.06975; ODbL-tagged OpenLitterMap photos are NOT
  used; caps / lids / cans only; in `data/external/taco/`).
  **Do not use Ultralytics YOLO (AGPL).**
- No hard-coded thresholds/paths — use YAML. Every module gets a pytest test; the pipeline
  must run without hardware (`FolderCamera`).
- Train on photos taken **inside the bin with the same ROI and lighting** as at run time.
  Mac-camera practice photos go to `data/raw/macbook`, real bin photos to `data/raw/own`.
- Quality gate before handing over code: `ruff format`, `ruff check src tests classifier.py __init__.py`,
  `pyright src tests classifier.py __init__.py` (0 errors), `pytest -q`.

## Developer environment
- macOS (M4, Apple Silicon): project at `~/Downloads/smart-bin-vision`, `.venv` with
  **Python 3.12** (system has 3.14 — do not use it for this project), torch device `mps`.
  Built-in camera is **index 1** (`configs/local.yaml`). Camera permission is granted to
  Terminal / Visual Studio Code.
- Windows desktop PC also used: `scripts/setup_windows.ps1`, `py -3`.
- VS Code: Run & Debug configs in `.vscode/launch.json` (doctor, cameras, preview, capture,
  prepare, train, evaluate, export, run).

## Working with the developer
- Before any install command, first give a **check** command; install only what is missing.
- **Shell commands without inline `# comments`** (zsh treats them as arguments).
- When changing code, give **file-by-file** instructions (or full file contents);
  the developer applies them in VS Code. Prefer full-file replacements for multi-line edits.
- Explanations in Turkish, focused on understanding the logic; visuals welcome.
- Do not put the developer's personal information in examples or sample data.

## Plan and status
| Week | Deliverable for vision |
|---|---|
| 5 | Part II report: vision targets (≥90 % accuracy on own test set, < 1 s per item) |
| 6 | Literature review: waste datasets & vision sorting projects |
| 7 | Laptop–microcontroller interface: vision output format |
| 8 | **Demo:** webcam photographs items inside the bin; Raspberry Pi vs laptop decision |
| 9 | **Demo:** classifier running live on the laptop, results to backend |
| 10–11 | Full system tests, final report |
| 12–13 | Jury (everyone must explain the whole system) |

Week of 30 Nov – 6 Dec 2026. Developer is mostly away 7–13 Dec, so the real work is
done **Mon–Wed (30 Nov – 2 Dec, intensive)**; Thu–Sun are light days and buffer.
```
 Mon ─ Does the TrashNet model work?        → baseline
 Tue ─ Does it work on the real camera?     → own data + retrain
 Wed ─ Which model is best + can others     → comparison, GitHub,
       use it?                                contract for Tolgahan
 ─────────────────────────────────────────────────────────────
 Thu–Sun ─ integration, report, handover note (light)
```

Must be done by Sun 6 Dec:
1. ONNX model + test report and confusion matrix
2. Live pipeline on the real camera: trigger + FaceGuard + ROI tuned
3. Own dataset v1 (≥ 60 photos per class, hard items included)
4. JSON/TCP contract with Tolgahan written down and tested
5. Code on GitHub; the team can run it from the README
6. Draft of the progress-report vision section
7. Handover note for 7–13 Dec

Status of the 7 deliverables (updated Tue 1 Dec evening):
1. ✅ ONNX model + test report (TrashNet + RealWaste, clean test 96.2 %)
2. 🟡 live pipeline works, but hand-held tests in front of a room fail (hand / room → "paper");
   needs the mock bin (fixed camera + plain floor) — **main blocker**
3. ❌ own dataset — not started (only public data so far)
4. 🟡 contract written + fake backend + TCP test passed; test with Tolgahan still open
5. ❌ GitHub push + README team section
6. ❌ progress-report section
7. ❌ handover note

Re-planned day by day (Tue 1 Dec evening). Success criteria for Sunday:
**own test set ≥ 90 %**, **mock-bin live test ≥ 18/20 items right or `uncertain`**, metal never
sent as a confident wrong label, latency < 1 s.
- **Tue 1 Dec (evening)** — phone photos of real items on a plain surface, no hands
  (`data/raw/phone/<class>/<item>/`, ≥ 10 items/class × 4–6 photos, incl. blue can, pink metal
  cup, bottle caps, crumpled paper, clear/matte plastic) → `smartbin classify` baseline →
  retrain → accuracy on phone test items. Dark-frame guard. EfficientNet-B0 run finishes.
- **Wed 2 Dec** — **build the mock bin**: cardboard box, plain light floor, lamp/LED fixed, camera
  fixed looking down (MacBook on a stand or a USB webcam). Preview → ROI on the floor only.
  `smartbin capture` in the mock bin: ≥ 60 photos/class, `n` before every new item → own
  dataset v1. Retrain on TrashNet + RealWaste + phone + own; `evaluate --source own`.
  MobileNetV3 vs EfficientNet-B0 decision. Per-class confidence thresholds if "paper" is
  still the default mistake (stricter threshold for paper → more `uncertain`).
- **Thu 3 Dec** — live test in the mock bin (20 items: drop, hands away), log accuracy,
  `uncertain` rate, latency; tune trigger thresholds on the mock-bin floor. TCP end-to-end
  with Tolgahan (contract + fake backend), agree the "metal sensor wins" rule. GitHub push +
  README "running it (team)". Webcam decision.
- **Fri 4 Dec** — progress-report vision section (architecture, data, results incl. today's
  failure analysis, KVKK, licences).
- **Sat 5 Dec** — buffer: more photos of the classes that still fail, retrain, re-test.
- **Sun 6 Dec** — handover note, final numbers, data + models to the team Drive.
- 7–13 Dec developer is away (little computer time): collect real waste items, talk to
  Abla about camera mount/LED, read papers, send test metrics list to Eren & Zeynep.

Pending decisions: 4th class `other` (glass/food) — week 5; which webcam model (decided: a USB
webcam on top, looking down — requirements in `docs/webcam.md`).

## Progress log
One line per finished task: `YYYY-MM-DD — what was done (key result)`.
- 2026-11-30 — Mac setup (Python 3.12 venv, torch `mps`); camera (index 1) + FaceGuard verified.
- 2026-11-30 — TrashNet prepared (`data/processed/splits.csv`, 1889 images).
- 2026-11-30 — Checks: `pytest -q` 20 passed, `ruff check .` clean, `smartbin doctor` ok.
- 2026-11-30 — TrashNet baseline trained: MobileNetV3-Large, 15 epochs (3 warm-up), best val
  acc 97.9 % at epoch 13 → `models/classifier.pt`, `models/train_history.json`.
- 2026-11-30 — `evaluate` on TrashNet test split: acc 96.5 % (n=286); recall paper 97.4 %,
  plastic 95.9 %, metal 95.2 % → `models/eval/` (report.json, confusion_matrix.png, mistakes.csv).
- 2026-11-30 — ONNX export + parity on 286 real test images via the run-time path: 286/286 same
  label, max |Δprob| 6e-6, latency median 4.8 ms on CPU. ONNX providers now in YAML
  (`model.providers`, default CPU: CoreML was 3× slower and shifted probs by 0.02).
- 2026-11-30 — Pipeline dry run (`run --folder`, empty → item → empty ×3): one trigger per item,
  3/3 correct, JSON matches the backend contract.
- 2026-11-30 — `git init` (main), `.gitignore` checked (no data/models/local config/abs paths),
  pyright added to dev extras and CI.
- 2026-11-30 — Live `smartbin run` on Mac camera: hand-held paper → paper 0.86, 7.6 ms. FaceGuard
  works (front camera sees the face often). **Found:** trigger learns the background once from the
  first frame and never updates it — if the camera moves it waits in WAIT_CLEAR forever. Fix on
  Tue (re-learn background when the chamber is stable and nothing fired).
- 2026-11-30 — FaceGuard switched Haar → YuNet (bundled, MIT). Haar flagged paper as a face
  (10.9 % of paper frames; with the 15-frame grace window paper in view blocked almost every
  frame) and missed 10 % of faces. YuNet @0.8: 99.3 % faces found, 0.5 % paper false alarms,
  4.5 ms/frame (Haar 13.8 ms). `privacy.face_detector` / `face_score_threshold` in YAML.
- 2026-11-30 — Trigger fix: background follows slow light drift while EMPTY (running average,
  `trigger.background_alpha`), and a scene that stays still in WAIT_CLEAR for
  `trigger.relearn_frames` (300 ≈ 10 s) becomes the new background — no more endless wait
  after the camera moves. 3 new tests (each fails with the fix disabled).
- 2026-12-01 — FaceGuard scope `roi` (default): a frame is dropped only if a face (box +25 %)
  reaches the ROI; a person next to the bin no longer stops sorting. Checked with 100 real
  faces: outside ROI 0 dropped, half into the ROI edge 98/98 detected dropped. Preview draws
  faces (red = blocking, orange = outside ROI).
- 2026-12-01 — Trigger learns the empty background only after `stable_frames` still frames
  (no false capture at start-up).
- 2026-12-01 — Own-data pipeline: `capture` puts an item number in each file name (`n` = next
  item); `prepare` splits per (class, source) by item (no item in both train and test, own
  photos 70/15/15, TrashNet split unaffected by new photos); `evaluate` reports accuracy per
  source and takes `--source own`. New manifest has a `group` column (old one kept as
  `data/processed/splits_v0_trashnet_old.csv`).
- 2026-12-01 — `train --augment strong` (default): random crop, any rotation, perspective,
  blur, light, random erasing. Same data, basic vs strong: clean test 97.9 / 96.9, mean of 5
  synthetic camera corruptions 92.2 / 93.1, tilted+small item 80.4 / 87.4. Live model is now
  strong (test 96.9 %, ONNX parity 286/286, 4.9 ms); old model in `models/baseline_v0/`.
  Real decision needs own photos (`evaluate --source own`).
- 2026-12-01 — Live test (narrow ROI `[0.30, 0.50, 0.40, 0.45]` in local config, strong model):
  notebook paper → paper 0.91. Found: paper left > 10 s was relearned as background, then a
  nudge counted it twice. Fix: trigger remembers the empty background from before a relearn
  and returns to it quietly when the item is taken away; `relearn_frames` 300 → 900 (~30 s).
- 2026-12-01 — `smartbin run --show`: live window with ROI coloured by trigger state (grey
  empty, yellow moving, green captured, red face), change %, and last label + probabilities.
  `doctor` now says when the face guard is OFF. Face guard was switched off on the MacBook for
  testing; the first capture was then the user's face in the ROI (classified "paper", image
  stored). Image deleted and the guard switched back on: keep it on, also for tests.
- 2026-12-01 — Trigger: an item swapped for another without the chamber emptying is now
  captured (view differs from the last capture by ≥ `swap_min_change` = 30 % of the item's
  area, then still); a nudge of a few pixels is not. Found while testing hand-held book/A4:
  after one false capture the trigger waited in WAIT_CLEAR and missed both. Note: the trigger
  compares brightness only, so the bin floor must contrast with items (avoid mid-grey).
- 2026-12-01 — RealWaste added (Paper + Cardboard → paper, Plastic, Metal; 2,657 images after
  removing 15 with a face). Manifest: 4,546 images; TrashNet split unchanged. Same test set,
  old model (TrashNet only) vs new (TrashNet + RealWaste, strong aug, 15 epochs, val 96.8 %):
  RealWaste 64.8 → **95.3 %** (plastic recall 35 → 95 %), TrashNet 96.9 → 97.9 %, all 96.4 %;
  mean of 5 synthetic camera corruptions 75.1 → 91.4 % (weakest: tilted + small item 78.5 %).
  New model is live (ONNX parity 300/300, 5.2 ms); previous one in `models/strong_trashnet_v1/`.
  Still unmeasured on our own camera/items (phone photos next).
- 2026-12-01 — Live test of the RealWaste model: hand-held notebook paper → paper 0.94–0.97 (old
  0.86–0.91); **blue aluminium drink can → paper 0.97 (wrong)**. Crops of that frame: plain
  wall alone → paper 0.90, can alone → paper 0.85 → the model reads light plain background as
  paper and does not know clean coloured cans. The swap rule also re-counted the same hand-held
  item many times. Fixes: (1) `model.crop_to_item` — the classifier sees only the item (box
  around pixels that differ from the empty floor, `trigger.item_box`), shown in `run --show`;
  (2) swap needs a different colour histogram of the item (`swap_max_similarity` 0.85), so a
  turned/nudged item is not counted again. Real fix for clean cans: own photos; and the metal
  sensor must override vision (note for Tolgahan).
- 2026-12-01 — Root cause of "metal can → paper": the model used the plain background. Empty
  plain surfaces → paper 0.69–0.87; test items shrunk to 40 % on a white wall → metal recall
  95.6 → 53.6 % (70/181 metal → paper). Fix: `--augment background` (default; half of the
  training photos shrunk 35–90 % onto random plain surfaces). Same data, 15 epochs: metal on
  white wall @40 % 53.6 → 92.8 % (metal→paper 70 → 9), on grey/wood 95–97 %; empty surfaces now
  plastic ~0.6 → `uncertain`; clean test 96.4 → 94.9 % (still rising at epoch 15). Live model is
  this one (parity 300/300, 5.1 ms); previous in `models/realwaste_v2/`. 25-epoch run started.
  All runtime photos deleted.
- 2026-12-01 — Backend contract written down: `docs/backend_contract.md` (fields, TCP JSON lines,
  `uncertain`, suggested rules incl. "metal sensor overrides vision", cases with no message,
  results dropped if the backend is down). `scripts/fake_backend.py` (stdlib only) validates
  and prints results so Tolgahan can test without vision; `tests/test_contract.py` sends
  results through `TcpJsonSink` and validates them.
- 2026-12-01 — 25 epochs with `--augment background` (val 96.6 %): clean test 94.9 → **96.2 %**
  (RealWaste 95.3, TrashNet 97.6, metal 97.8 %); background robustness kept (small metal on
  white wall 92.3 %, paper on plain surfaces 86–95 %); empty surfaces stay `uncertain`. Now the
  live model (parity 300/300); 15-epoch version in `models/background15/`.
- 2026-12-01 — Dark-frame guard: a chamber darker than `trigger.min_brightness` (mean 20/255)
  is skipped like a face frame, with one "too dark - check the LED / lid" warning (a covered
  camera had been classified "paper" 0.89). `run --show` shows TOO DARK.
- 2026-12-01 — Live test of the 25-epoch model (hand-held, in front of a room): paper right;
  can bottom → metal 0.77; when the hand or the room fills the view → still "paper" (also a red
  plastic cap, metal glasses frame). Conclusion: next progress needs the mock bin + own data.
- 2026-12-01 — **Model decision: MobileNetV3-Large.** Same data, `background` aug, 25 epochs:
  MobileNetV3-Large 96.2 % (plastic 92.9, metal 97.8) vs EfficientNet-B0 94.2 % (plastic 89.2,
  metal 93.9), ~45 vs ~63 s/epoch. EfficientNet-B0 also fails the ONNX parity check with the
  classic exporter (max logit diff ~3); the new exporter needs `onnxscript` (not installed).
- 2026-12-01 — Added `--augment hands` (default): items also on busy scenes (RealWaste food /
  vegetation / textile, `paths.clutter_dirs`) + synthetic shaded fingers; and per-class
  thresholds `model.class_thresholds` (default none). 25-epoch run training.
- 2026-12-01 — `--augment hands` model (25 epochs, val 97.1 %) is live, with
  `class_thresholds: {paper: 0.80}`. vs previous live model: clean test 96.2 → 95.8 %; with
  synthetic fingers over test items plastic 85.8 → 93.9 %, metal 92.8 → 93.9 %, non-paper
  called paper 3.6 → 1.3 %; **hand only, no item: confident (≥ 0.70) 93/200 → 11/200**,
  confident paper (≥ 0.85) 30 → 0; plain-background test equal or better (plastic up).
  Paper 0.80: 5.9 % of correct papers become `uncertain`. Caveat: the hand test uses the same
  kind of synthetic fingers the model was trained on — real hands need a live check.
  Previous model in `models/background25/`.
- 2026-12-01 — Live test of the `hands` model (hand-held, in front of a room, 17 captures):
  notebook paper → paper 0.97–0.98; **blue can in hand → metal top class 0.53–0.67** (paper
  0.24–0.38; same scene was paper 0.97 in the morning) → `uncertain`; shoulder/shirt → mostly
  `uncertain` (paper threshold 0.80 caught a paper 0.75); game controller → `uncertain`.
  Still wrong: **red plastic bottle cap in hand → metal 0.71**; small plain-wall crop → paper
  0.98. Next: small plastics and real chamber floor need own photos (mock bin).
- 2026-12-02 — Team-repo integration (branch `integration`): root `classifier.py` with
  `classify(image)` wrapper around `OnnxClassifier`, `requirements*.txt` (pinned), README in
  EN + TR. Before/after check on 24 test images from a simulated team-repo root: 24/24
  identical label, confidence and scores. 74 tests pass. Team repo on GitHub still empty.
- 2026-12-02 — Tools for the mock-bin day: `preview` draws the ROI with the mouse and saves it to
  `configs/local.yaml` (`s`); `classify` lists the wrong items (capture item number / item
  folder); **`capture` now saves the same item crop the live pipeline classifies**
  (`ItemTrigger.item_box`, `model.item_margin`): start with the box empty, `b` learns the floor,
  no item = no photo (before, training photos were the whole ROI while live saw the item crop).
- 2026-12-02 — Wed/Thu tools: `smartbin promote` (new model live, old one to
  `models/<version>/`), `smartbin purge` (all runtime images now), `smartbin livetest` (true
  class after each live result → CSV + report with the week's pass criteria), preview item
  lock (`b`). Backend contract v2: option C `classify()` + sorting table from the project
  design (metal needs the sensor, plastic on vision alone, rest → paper); fake backend follows
  it. `classifier.py` sets `SMARTBIN_HOME` so option A works from the team repo root. 99 tests.
- 2026-12-02 — **Drinking Waste model live** (`mobilenet_v3_large-20261202-2002`, models/exp_dw25,
  TrashNet + RealWaste + Drinking Waste crops, `hands` aug, early stop at epoch 21, val 97.8 %).
  Same test split vs previous live model (raw top-1): Drinking Waste 85.3 → **99.7 %** (cans
  75.1 → 99.4 %; old model called cans mostly "plastic"), RealWaste 94.8 = 94.8, TrashNet
  97.2 → 97.9, all 92.0 → **97.4 %**; ONNX parity 300/300, 5.0 ms. Regression found: 25/200
  synthetic empty plain floors → confident "plastic" (old 0/200) → `class_thresholds` now
  `{paper: 0.80, plastic: 0.85}`: floors 0/200; with live thresholds test right 84.4 → 90.9 %,
  uncertain 13.0 → 8.2 %, wrong "plastic" (wrong gate) 20 → 2. Previous model in
  `models/hands25/`. Caveat: Drinking Waste test crops come from the same photo sessions as
  its training crops (optimistic); real cans in the mock bin still to be checked live.
- 2026-12-02 — **TACO model live** (`mobilenet_v3_large-20261202-2038`, models/exp_taco25; + TACO
  CC BY 4.0 caps/lids/cans, ODbL photos skipped; early stop at epoch 20, val 97.2 %). Same test
  split vs the Drinking Waste model (raw top-1): TACO 67.9 → **83.9 %** (plastic caps/lids 52 →
  86 %), RealWaste 94.8 → 95.0, TrashNet 97.9 → 97.2, Drinking Waste 99.7 = 99.7, all 96.0 →
  96.7 %. With live thresholds (paper 0.80, plastic 0.85): right 88.7 → 89.4 %, TACO caps right
  5 → 11 of 21, wrong "plastic" 2 → 0; empty plain floors 1/200 confident "metal" (safe: metal
  needs the sensor). ONNX parity 300/300, 5.2 ms. Previous model in `models/dw25/`. Live check
  (red cap, plastics, can) still to do.
- 2026-12-02 — `preview` shows the item crop the model gets ("model sees", top-right). Test-time
  augmentation `model.tta: true` (default): crop + h-flip + 90° + 270° in one batch, probs
  averaged. Test split, live model: top-1 96.7 → 97.4 %, confident wrong 5 → 3, TACO 37 → 39/56,
  empty floors confident 1 → 0/200; 5 → ~21 ms per item. Used by pipeline, preview, capture,
  `classify` command and `classify()`; export parity still checks the plain model.
- 2026-12-02 — **Tried and rejected: masking the background** of the item crop (pixels outside
  the item filled with a flat colour). TACO val+test items with their true polygons (n=118,
  live model + TTA): no mask 86.4 %, perfect mask light grey 78.8 %, white 72.9 %; mask missing
  15 % / 30 % of the object (what a diff mask does to clear plastic) 55.9 / 59.3 %. The model
  never saw masked items, and live masks would be imperfect → not implemented. Background
  influence is handled by a correct floor-only ROI, the item crop and `--augment hands`.
- 2026-12-02 — **All-plastics TACO model live** (`mobilenet_v3_large-20261202-2140`,
  models/exp_taco_plastics25; TACO now also bottles, film, wrappers, bags, cups, containers,
  straws, utensils, styrofoam: 1,260 plastic crops; crisp packets / paper cups left out; val
  97.0 %). Fair comparison (test items neither model trained on, n=1288, TTA + live thresholds):
  varied plastics (TACO) right 30.4 → 62.6 % (top-1 66.7 → 91.8 %), all right 82.1 → 83.6 %,
  confident wrong 24 → 17. Regressions: TACO metal caps/cans → "plastic" 0 → 6 (safe: metal
  sensor wins); empty floors reach plastic 0.873 → **`class_thresholds.plastic` 0.85 → 0.90**
  (0/200). Previous model in `models/taco_caps/`. Developer's live result before this: metal and
  paper fine, red cap fine, "some plastics still wrong". ROI in local.yaml still NOT saved.
- 2026-12-02 — Mock-bin preview with the all-plastics model (ROI finally saved in local.yaml:
  `[0.484, 0.260, 0.224, 0.199]`, `b` + item lock, TTA): developer reports metal, paper and
  plastics now "better and correct" (earlier models: can → paper, red cap → paper, several
  plastics wrong). Next: `smartbin livetest --items 20`, then `smartbin purge`.
