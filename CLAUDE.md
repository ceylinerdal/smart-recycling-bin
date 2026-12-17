# CLAUDE.md — smart-bin-vision

Context for any Claude session (Claude Code, chat) working on this repo.
Code, comments, commit messages and docs are in English. Personal working notes (developer
environment, week plan, progress log) live in `CLAUDE.local.md`, which is git-ignored.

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
  early stopping. Inference: **ONNX Runtime** (no torch at run time). Runs on the **laptop** — no Raspberry Pi (decided 5 Dec).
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
  used; caps / lids / cans, plastics, cartons (→ paper, 17 Dec); in `data/external/taco/`).
  **Do not use Ultralytics YOLO (AGPL).**
- No hard-coded thresholds/paths — use YAML. Every module gets a pytest test; the pipeline
  must run without hardware (`FolderCamera`).
- Train on photos taken **inside the bin with the same ROI and lighting** as at run time.
  Mac-camera practice photos go to `data/raw/macbook`, real bin photos to `data/raw/own`.
  Checked phone photos of items (no people, EXIF removed) go to `data/own_dataset/<class>/<item>/` (in git).
- Quality gate before handing over code: `ruff format`, `ruff check src tests classifier.py __init__.py`,
  `pyright src tests classifier.py __init__.py` (0 errors), `pytest -q`.

## Plan and status
| Week | Deliverable for vision |
|---|---|
| 5 | Part II report: vision targets (≥90 % accuracy on own test set, < 1 s per item) |
| 6 | Literature review: waste datasets & vision sorting projects |
| 7 | Laptop–microcontroller interface: vision output format |
| 8 | **Demo:** webcam photographs items inside the bin (laptop; no Raspberry Pi — decided) |
| 9 | **Demo:** classifier running live on the laptop, results to backend |
| 10–11 | Full system tests, final report |
| 12–13 | Jury (everyone must explain the whole system) |

Pending decisions: 4th class `other` (glass/food) — week 5; which webcam model (decided: a USB
webcam on top, looking down — requirements in `docs/webcam.md`).
