# smartbin-vision

**English** | [Türkçe](README.tr.md)

Vision & classification subsystem of the **Smart Recycling Bin (P02)**.
It answers one question: *what is the item in the input chamber — paper, plastic or metal?*
Works the same on **Windows** and **macOS** (and Linux / Raspberry Pi).
In the team repository this folder is `computer_vision/`.

```
camera ─► privacy guard ─► ROI crop ─► trigger ─► classifier ─► confidence check ─► result
 (USB)    (drop faces)    (chamber)   (item still)  (ONNX)      (retake ≤2)        (JSON → backend)
```

What this module does **not** do: serial port, servos, the final sorting decision, logging
for the dashboard, the dashboard itself. Those belong to the backend, electronics and UI.

> Project context, decisions and rules for AI-assisted work: see `CLAUDE.md`.

## 1. Quick start for the team: `classify()`

### Install
Python 3.11 or 3.12. Run-time libraries only (no PyTorch needed):
```bash
pip install -r computer_vision/requirements.txt
```

### Model files
Put both files from the team Drive into `computer_vision/models/`:
```
computer_vision/models/classifier.onnx   the trained model (git-ignored, ~16 MB)
computer_vision/models/classifier.json   class order, input size, model version
```
If they are missing, `classify()` raises `FileNotFoundError` saying where to put them.
Always copy **both** files from the same export: the `.json` stores the SHA-256 of its `.onnx`,
and `smartbin doctor` (or a warning at start-up) reports `MISMATCH` when they differ.

### Example
Run from the **team repository root** (so that `computer_vision` can be imported):
```python
import cv2
from computer_vision.classifier import classify

chamber = cv2.imread("chamber.jpg")      # OpenCV BGR image of the bin chamber
result = classify(chamber)               # a file path works too: classify("chamber.jpg")
print(result["label"], result["confidence"])
```
Start backend scripts from the root as a module (`python -m backend.main`) or put the root
on `PYTHONPATH`. The model is loaded once, on the first call; later calls take ~5 ms on a
laptop CPU.

### Input and output
| | Format |
|---|---|
| Input | OpenCV **BGR** `numpy` array, shape `(H, W, 3)`, `uint8` — or the path of an image file. RGB images (e.g. PIL) must be converted first: `cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)`. |
| What to pass | The inside of the bin chamber (the ROI crop), **never a frame with people in it** (see §7). |
| Output | `{"label": "paper" \| "plastic" \| "metal", "confidence": float, "scores": {label: float}}` |

```python
{"label": "plastic", "confidence": 0.91,
 "scores": {"paper": 0.06, "plastic": 0.91, "metal": 0.03}}
```
`label` is always the class with the highest score and the scores sum to 1.
`classify()` returns the **raw** result: no threshold, no `"uncertain"`. The backend decides
(e.g. metal sensor overrides vision, low confidence → default bin).

For your own settings use the class:
`VisionClassifier(model_path=..., providers=...)`, then `.classify(image)`.

## 2. Live pipeline (camera owned by vision)

Instead of calling `classify()` on single images, vision can run the whole flow: it watches
the camera, waits until an item lies still, drops frames with faces, classifies the item
and sends one result per item. This is the contract in `docs/backend_contract.md`.

Same Python process:
```python
from smartbin_vision import build_pipeline, CallbackSink

def on_result(r):            # r is a ClassificationResult
    print(r.label, r.confidence)

build_pipeline(sink=CallbackSink(on_result)).run()
```
Separate program: `smartbin run --tcp --port 5055` sends one JSON line per item:
```json
{"item_id": 7, "label": "plastic", "confidence": 0.91,
 "probs": {"paper": 0.06, "plastic": 0.91, "metal": 0.03},
 "retakes": 0, "latency_ms": 180, "model_version": "mobilenet_v3_large-20261203-1410",
 "timestamp": "2026-12-03T11:10:42.120+00:00"}
```
Here `label` is `"uncertain"` when confidence stays below the threshold after retakes; the
backend then relies on the metal sensor / default rule. `scripts/fake_backend.py` receives
and checks these messages without the real backend.

## 3. Install for development

### macOS
```bash
bash scripts/setup_mac.sh          # core + tests + inference
bash scripts/setup_mac.sh train    # + training libraries
source .venv/bin/activate
```

### Windows (PowerShell)
```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1          # core
powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1 -Train   # + training
.\.venv\Scripts\Activate.ps1
```
Both scripts check what is already there, create `.venv` only if it is missing,
install only the requested extras, then run the tests and `smartbin doctor`.

### Dependency files
| File / extra | Contains | Who needs it |
|---|---|---|
| `requirements.txt` | numpy, opencv-python 4.x, PyYAML, onnxruntime (exact tested versions) | anyone running the bin |
| `requirements-train.txt` | + torch, torchvision, scikit-learn, matplotlib, onnx, pytest, ruff, pyright | the person training the model |
| `pyproject.toml` extras `infer`, `train`, `dev` | the same, as version ranges (`pip install -e ".[dev,infer,train]"`) | development, `smartbin` command |

## 4. Commands (identical on both OSes)

Run them **inside this folder** (`cd computer_vision` in the team repository): paths such as
`models/` and `configs/` are found from the current folder.

| Command | What it does |
|---|---|
| `smartbin doctor` | checks Python, libraries, torch device (CUDA / MPS / CPU), face guard, model |
| `smartbin cameras` | lists working camera indices (USB webcam is usually 1) |
| `smartbin preview` | live view with the ROI box and privacy status; drag with the mouse (or `i`/`j`/`k`/`l` move, `+`/`-` size) to set a new ROI, `s` saves it to `configs/local.yaml`, `r` resets; learns the empty floor by itself (`b` re-learns) and marks each item automatically (yellow ITEM box) with the model's live label |
| `smartbin roi X Y W H` | set the ROI from the terminal (fractions of the frame; the grid in `preview` shows them); `smartbin roi` alone prints the current one |
| `smartbin roi --auto` | with the bin **empty** and the LED on: finds the plain floor and saves it as the ROI (`--dry-run` only prints it); see `docs/roi_setup.md` |
| `smartbin capture` | collect dataset photos: `b` learn the empty floor, `p` paper, `l` plastic, `m` metal, `o` other, `n` next item |
| `smartbin prepare <folders>` | train/val/test manifest, duplicates removed, split by item |
| `smartbin train` | transfer learning (MobileNetV3-Large by default) |
| `smartbin evaluate` | accuracy, per-class report, confusion matrix, list of mistakes |
| `smartbin export` | ONNX model + metadata, checked against PyTorch |
| `smartbin livetest --items 20` | live test in the bin: after each result press the true class (`p`/`l`/`m`, `x` skip); prints accuracy, `uncertain` rate, latency and the pass criteria; rows in `runtime/livetest/*.csv` (no images) |
| `smartbin livetest --resume` / `--report` | continue a stopped test up to `--items` in total / one report of all test files without a camera |
| `smartbin purge` | delete all runtime images now (`--results` also deletes `results.jsonl`); the dataset is not touched |
| `smartbin promote <folder>` | make a trained + exported model live; the old live model moves to `models/<its version>/` (go back the same way) |
| `smartbin classify <photos>` | label still photos, no camera needed; with class folders it shows accuracy per class and which items (capture item number or item folder) were wrong |
| `smartbin run` | live sorting; `--show` window, `--folder imgs/` to replay photos, `--tcp` to send to backend |

`python -m smartbin_vision <command>` works too.

## 5. Data collection, training, evaluation
```bash
smartbin cameras
smartbin preview --camera 1
smartbin capture --camera 1
smartbin prepare data/external/trashnet/dataset-resized data/external/realwaste/realwaste-main/RealWaste data/external/drinking_waste/DrinkingWaste data/external/taco/TACO data/own_dataset data/raw/own
smartbin train --epochs 25 --out models/exp_new
smartbin evaluate --checkpoint models/exp_new/classifier.pt --source own
smartbin export --checkpoint models/exp_new/classifier.pt --out models/exp_new/classifier.onnx
smartbin promote models/exp_new
smartbin run --camera 1 --show
```
- `preview`: set the ROI (mouse or `i`/`j`/`k`/`l`, `+`/`-`) so it covers only the chamber floor, press `s` to save it.
- `capture`: start with the box **empty** and press `b` (learns the floor). Each photo is the
  same item crop the live pipeline classifies (yellow box, with the model's live label above it);
  no item on the floor = not saved.
  Photos inside the bin, LED on, `n` before every new item; saved to
  `data/raw/own/<class>/`. Aim for 60+ photos per class.
- `evaluate`: results in `models/eval/` (`report.json`, `confusion_matrix.png`, `mistakes.csv`).
- Datasets: TrashNet (MIT), RealWaste (CC BY-NC-SA 4.0) and Drinking Waste (CC0; download the
  Dataset Ninja archive, extract to `data/external/drinking_waste/raw`, then
  `python -I scripts/import_drinking_waste.py data/external/drinking_waste/raw --out data/external/drinking_waste/DrinkingWaste`)
  and TACO (CC BY 4.0, ODbL-tagged photos skipped; `scripts/import_taco.py`, see its docstring)
  in `data/external/` (git-ignored, team Drive). Our own item photos: `data/own_dataset/`
  (in git: checked phone photos, one folder per item, no people, EXIF removed - see its README);
  bin captures in `data/raw/own/` (git-ignored).

## 6. Configuration
Defaults ship inside the package (`src/smartbin_vision/default.yaml`).
Copy `configs/local.example.yaml` to `configs/local.yaml` and change only what differs on
your computer (camera index, ROI). `local.yaml` is git-ignored. `classify()` reads the model
path and ONNX providers from the same files.

## 7. Privacy (KVKK, Law 6698)
The module must not process personal data:
- The camera looks only into the bin chamber. Everything outside the ROI is cut away first.
- Face guard (YuNet): a frame in which a face reaches the ROI is dropped — never classified,
  never stored. `capture` saves only the item crop inside the ROI and refuses frames with a face.
- No audio, no video recording, no cloud API. Results contain no image.
- Runtime images are deleted after `retention_days` (default 30); `smartbin purge` deletes
  them all at once (do it after every test where hands or the room were in view).
- `classify()` has no face guard of its own: pass it chamber images only.

Details and licences: `docs/privacy.md`.

## 8. Layout
```
computer_vision/         (this repository)
├── classifier.py        classify() entry point for the team repository
├── __init__.py          makes the folder importable as `computer_vision`
├── requirements.txt     run-time dependencies (pinned)
├── requirements-train.txt
├── src/smartbin_vision/
│   ├── default.yaml     package defaults (every threshold / timing lives here)
│   ├── config.py        layered settings: default.yaml → configs/local.yaml → --config
│   ├── types.py         ClassificationResult (the JSON sent to the backend)
│   ├── platform.py      Windows / macOS differences (camera backend, torch device)
│   ├── io_utils.py      image I/O safe for non-ASCII paths (Windows)
│   ├── camera.py        OpenCVCamera, FolderCamera, list_cameras
│   ├── privacy.py       ROI crop, face guard (KVKK), ROI drawing / keys
│   ├── trigger.py       item present → stable → fire once; item box; early-decision hint
│   ├── preprocess.py    shared by training and inference
│   ├── classifier.py    ONNX Runtime classifier, thresholds, TTA, live label
│   ├── pipeline.py      full flow: face guard → trigger → classify → retake → sink
│   ├── output.py        Callback / TCP / stdout sinks
│   ├── storage.py       results.jsonl, images, retention, purge
│   ├── viewer.py        OpenCV windows: preview, run --show, livetest prompts
│   ├── capture.py       dataset collection tool
│   ├── batch.py         `smartbin classify`: still photos, items with mistakes
│   ├── livetest.py      live test CSV + report
│   ├── promote.py       make a trained model live, keep the old one
│   ├── cli.py           `smartbin` command (thin: parses arguments, calls the modules)
│   ├── assets/          YuNet face model (MIT)
│   └── training/        prepare, data, models, train, evaluate, export
├── configs/             local.example.yaml (copy to local.yaml, git-ignored)
├── scripts/             setup_mac.sh, setup_windows.ps1, fake_backend.py,
│                        import_drinking_waste.py, import_taco.py
├── tests/               pytest, hardware-free: one test_<module>.py per module
├── docs/                backend_contract, privacy, webcam, roi_setup, compute_platform,
│                        test_plan_vision, progress_report_vision, handover
├── data/own_dataset/   our own item photos (in git, see its README)
├── data/  models/  runtime/   (other contents git-ignored)
└── .github/workflows/ci.yml   tests on Windows + macOS, Python 3.11 / 3.12
```

## 9. Rules
- Thresholds and paths live in YAML, never hard-coded.
- No image and no personal data leave the subsystem — see `docs/privacy.md`.
- Every module has a test; the full pipeline runs without hardware (`FolderCamera`).
- Train on photos taken **inside the bin with the same ROI and lighting** used at run time.
- Quality gate: `ruff format`, `ruff check src tests classifier.py __init__.py`,
  `pyright src tests classifier.py __init__.py`, `pytest -q`.
