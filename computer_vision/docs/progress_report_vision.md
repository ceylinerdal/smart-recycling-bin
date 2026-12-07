# Progress report — Vision & classification subsystem (draft)

P02 Smart Recycling Bin · XXX497 Engineering Design · status 6 Dec 2026.
Numbers marked *(live test)* come from the mock-bin test: 11 of the planned 20 items (not
enough test items at hand); to be finished with real waste items.

## 1. Role and targets

The vision subsystem looks at each item dropped into the bin and tells the backend whether it
is **paper, plastic or metal** — or `uncertain` when it is not sure, so the backend can fall back
to the inductive metal sensor / default rule. It runs on the laptop (no cloud), and its only
output is a small JSON message per item; images never leave the subsystem.

| Target (Part II report) | Value | Status |
|---|---|---|
| Accuracy on our own test items | ≥ 90 % | public test split 95.5 % top-1; mock-bin live 10/11 right or `uncertain` (11 of 20 items) |
| Time per item | < 1 s | ~20 ms median, 143 ms max (live, MacBook M4 CPU) |
| Metal never confidently wrong | 0 | 0 so far (live) |
| No personal data processed | KVKK 6698 | ROI + face guard + retention, see §7 |

## 2. Architecture

```
 webcam ─► FaceGuard ─► ROI crop ─► ItemTrigger ─► item crop ─► CNN (ONNX) ─► threshold ─► JSON ─► backend
 (top,     (YuNet:      (floor     (empty → moving   (box around  MobileNetV3   per class,     one line
  looking   drop frame   only)      → still → shot)   changed      -Large, TTA   ≤ 2 retakes    per item,
  down)     if a face                                  pixels)      ×4)                         TCP 5055
            reaches ROI)
```

- **ROI crop:** only the bin floor is analysed; everything outside is discarded first.
- **ItemTrigger:** learns the empty floor, waits until a change appears, stops moving and does
  not touch the ROI border (an arm reaching in), then takes one picture. It follows slow light
  drift, re-learns the floor after a permanent change, catches an item swapped for another and
  does not count a nudged item twice. Frames darker than a threshold (covered lens / LED off)
  are skipped with a warning.
- **Item crop:** the classifier sees only the box around the pixels that differ from the empty
  floor — this removed the "plain background → paper" error (§6).
- **Classifier:** MobileNetV3-Large (ImageNet pre-trained, fine-tuned), exported to ONNX and run
  with ONNX Runtime (no PyTorch at run time; runs on the laptop CPU). Test-time augmentation:
  the crop is classified 4 ways (original, mirror, 90°, 270°) and the probabilities averaged.
- **Decision:** top class if its probability is above its threshold (0.70; paper 0.80,
  plastic 0.90), otherwise up to 2 retakes, then `uncertain`.
- **Output:** `{"item_id", "label", "confidence", "probs", "retakes", "latency_ms",
  "model_version", "timestamp"}` over TCP (JSON lines, port 5055) or a Python call
  `classify(image)`. Contract: `docs/backend_contract.md`.

All settings (thresholds, ROI, camera index, trigger timing) live in YAML; the whole pipeline
also runs from a folder of images, so it is tested without hardware (121 automated tests).

## 3. Data

| Source | Licence | Paper | Plastic | Metal | Notes |
|---|---|---:|---:|---:|---|
| TrashNet | MIT | 997 | 482 | 410 | paper + cardboard → paper; glass/trash not used |
| RealWaste | CC BY-NC-SA 4.0 (stricter of two) | 950 | 921 | 786 | 15 photos with a face removed |
| Drinking Waste | CC0 1.0 | — | 1,493 | 1,126 | cans → metal, PET/HDPE → plastic, glass skipped |
| TACO v1.0 | CC BY 4.0 | — | 1,260 | 246 | object crops; ODbL photos not used |
| **Total** | | **1,947** | **4,156** | **2,568** | **8,671** images (train 6,087 / val 1,282 / test 1,302) |

The split is made per item (no item in both training and test). Own photos taken in the bin
can be added the same way (`data/raw/own`, split 70/15/15 by item) and evaluated separately.

Citations: TrashNet (github.com/garythung/trashnet); RealWaste (doi:10.24432/C5SS4G); Drinking
Waste (Kaggle arkadiyhacks/drinking-waste-classification); TACO (Proença & Simões,
arXiv:2003.06975).

## 4. Training

- Transfer learning in two phases: 3 epochs with the backbone frozen, then fine-tuning of the
  whole network; class-weighted loss (plastic is the largest class), early stopping on
  validation accuracy (live model: best epoch 13, val 97.0 %).
- Augmentation built for the bin camera: random crop, any rotation, perspective, blur,
  brightness/colour; half of the items shrunk onto **plain surfaces** (so the background is not
  a clue); items on busy scenes with **synthetic fingers** (hands near the item).
- Model choice (same data, 25 epochs):

| Model | Test acc. | Plastic recall | Metal recall | Time/epoch | ONNX parity |
|---|---:|---:|---:|---:|---|
| **MobileNetV3-Large** | **96.2 %** | **92.9 %** | **97.8 %** | ~45 s | 300/300 identical |
| EfficientNet-B0 | 94.2 % | 89.2 % | 93.9 % | ~63 s | fails (logit diff ~3) |

## 5. Results

**Test split (1,302 images not used in training), live model
`mobilenet_v3_large-20261202-2140`:**

| Source | n | Top-1 accuracy |
|---|---:|---:|
| TrashNet | 286 | 97.2 % |
| RealWaste | 401 | 94.8 % |
| Drinking Waste | 395 | 100 % |
| TACO (varied real litter) | 220 | 86.4 % |
| **All** | **1,302** | **95.5 %** |

Per class: paper precision/recall 97.3 / 97.6 %, plastic 96.9 / 94.1 %, metal 92.0 / 96.1 %.
Confusion matrix: `models/eval/confusion_matrix.png`.

**With the live decision rule** (TTA + thresholds): right 83.1 %, `uncertain` 15.6 %,
**confidently wrong 1.3 %** (17 / 1,302: 10 plastic → metal, 6 metal → plastic, 1 paper →
metal). The thresholds trade answers for safety: an `uncertain` item is handled by the sensor /
default rule instead of opening a wrong gate.

**Speed:** ONNX model 5 ms per image on CPU (MacBook M4), ~20 ms with TTA; whole pipeline
per item 15–143 ms in the live test (target < 1 s).

**Early decision (6 Dec).** Most of the time from "item seen" to "message sent" was spent
waiting for the item to lie fully still (6 frames). Now the item is also classified while it
settles; if 2 frames in a row agree with at least the class threshold **+ 0.05**, the result is
sent at once, otherwise the normal path decides. On the test split with motion blur this
decides ~61 % of items early with unchanged quality (right 83.2 vs 83.1 %, confident wrong 17
vs 17 of 1,302); without the extra margin it would add 1–4 confident mistakes, and deciding
while the item is still falling fast (strong blur) doubles them, so it is not done.
Simulated drop at 30 fps: first sight → message **~0.35 s → 0.20 s** for sure items,
hand-placed item 0.65 → 0.50 s; unsure items unchanged. One message per item is kept (an item
that rolls on after an early decision is not counted twice). To confirm in the live test.
The backend currently waits up to 1 s for the metal sensor on every non-metal item — the
largest remaining delay (backend setting `sensor_wait_seconds`).

**Mock-bin live test** *(live test, 11 of 20 items: 7 plastic, 2 paper, 2 metal)*: right 6,
`uncertain` 4, wrong 1 → **10/11 right or `uncertain` (90.9 %)**; the one mistake was a plastic
item → paper 0.86 (sent to the paper bin, no wrong gate opened). Metal never confidently wrong,
no non-plastic item labelled `plastic`; latency median 20 ms, max 143 ms. Pass: safe rate
≥ 90 %, no confident wrong metal, latency < 1 s. **Not met: `uncertain` rate 36 %** (target
≤ 25 %): one plastic item scored 0.89, just under the plastic threshold 0.90, and one metal and
one paper item had the wrong top class at low confidence (0.65 paper, 0.53 plastic), so the
threshold correctly held them back. Caveats: 11 items is a small sample (metal and paper 2
each); the test should be finished with ~9 more items, mostly paper and metal.

## 6. Problems found and how they were solved

| Problem (found in live tests) | Cause | Fix | Effect |
|---|---|---|---|
| Blue aluminium can → "paper 0.97" | model used the light plain background as a paper clue | classify only the item crop; train with items shrunk onto plain surfaces | metal on white wall 53.6 → 92.8 % |
| Hand or room in view → "paper" | no hands in training data | busy-background + synthetic-finger augmentation; paper threshold 0.80 | hand-only confident 93/200 → 11/200 |
| Gate opening counted as a 2nd item (found by simulation against the firmware, 7 Dec) | after a decision the gate opens under the item for 1.5 s; the open lid looks like a different item to the swap rule | no swap capture for `trigger.swap_hold_frames` (90 ≈ 3 s) after a capture | 1 item → 2 messages before, 1 after (test) |
| Cans called "plastic" | few clean drink cans in data | Drinking Waste data set | cans 75 → 99 % |
| Bottle caps wrong | no caps in data | TACO caps/lids, then all TACO plastics | TACO plastics 30 → 63 % right (live rule) |
| Empty floor → confident "plastic" | side effect of new plastic data | plastic threshold 0.85 → 0.90 | empty floors 0/200 confident |
| Haar face detector flagged paper as a face | old detector | YuNet (MIT) | 99.3 % faces found, 0.5 % false alarms |
| Trigger waited forever after the camera moved; double counts | background learned once | background follows light drift, re-learns, remembers empty floor | 3 regression tests |
| Arm reaching in triggered a photo | change touched the ROI border | trigger waits while the change touches the border | — |

Tried and **rejected**: masking the background of the item crop (accuracy 86 → 79 %; the
model never saw masked items and live masks are imperfect).

## 7. Privacy (KVKK, Law 6698) and licences

- Only the ROI (bin floor) is processed; the rest of each frame is discarded immediately.
- **FaceGuard** (YuNet, threshold 0.8): any frame in which a face (box + 25 %) reaches the ROI
  is dropped and never classified or stored; a 15-frame grace window follows.
- No audio, no video recording, no cloud services. Stored item crops are deleted after
  `retention_days` (30) or at once with `smartbin purge`; the backend message contains no image.
- 15 RealWaste photos containing a face were removed from the training data.
- Software licences: OpenCV Apache-2.0, PyTorch/torchvision BSD, ONNX Runtime MIT, YuNet MIT.
  Ultralytics YOLO (AGPL) deliberately not used.

## 8. Integration and next steps

- Contract with the backend written and tested with a fake backend (`scripts/fake_backend.py`);
  suggested rule: metal needs the inductive sensor, plastic gate on vision alone, everything
  else → paper. End-to-end test with the backend: open.
- Vision code is in the team repository as `computer_vision/`.
- Known weaknesses: a confident metal → plastic still happens on the test split (6 / 1,302)
  — this is the only mistake that opens a wrong gate on vision alone; thin/clear plastics can
  look like paper. Analysis (val + test, 7 cases, all TACO outdoor litter, plastic
  0.91–0.98): 2–3 are mislabelled or unrecognisable crops, the rest crushed or blurred cans.
  A stricter plastic threshold is no fix (0.95 removes 5 of 7 but sorts only 40 % of plastics
  instead of 72 %), so the safeguard is the backend rule "metal sensor always wins".
- Computing platform (decided): the laptop runs vision; no Raspberry Pi — the laptop has a wide
  margin on the 1 s target and a Pi adds cost and risk (`docs/compute_platform.md`). Planned: complete the 20-item mock-bin test, a fixed top-down USB webcam
  (`docs/webcam.md`; a front-facing laptop camera also sees people leaning over the bin, which pauses sorting),
  more bin photos of the items that fail.
