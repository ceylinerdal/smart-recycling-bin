# Privacy and legal compliance — vision subsystem

Scope: the camera, images, dataset and model of the Smart Recycling Bin (P02).
This is an engineering design note for the course, not legal advice.

## 1. KVKK (Law No. 6698 on the Protection of Personal Data)

Goal: **the vision subsystem should not process personal data at all.**
A person's face, body or anything that identifies them is personal data; a photo of an
empty plastic bottle is not.

| KVKK principle (Art. 4) | How the design meets it |
|---|---|
| Lawful and fair processing | Camera looks only into the input chamber; a sticker on the bin says so |
| Specific, explicit purpose | Images are used only to classify waste and measure accuracy |
| Relevant, limited, proportionate (data minimisation) | `crop_roi` discards everything outside the chamber before any other step |
| Kept only as long as needed | Runtime images are deleted after `retention_days` (default 30); `smartbin purge` deletes them all after a test |
| Data security (Art. 12) | Images stay on the laptop / team Drive with restricted sharing; no cloud API |

Technical measures in the code:
- **ROI crop** (`privacy.crop_roi`): only the chamber area is kept.
- **Face guard** (`privacy.FaceGuard`): faces are searched in the full frame; a frame is
  dropped (never classified, never stored) when a face, with its box grown by 25 %,
  reaches into the ROI. A face outside the ROI is cut away by `crop_roi` anyway, so a
  person next to the bin does not stop sorting (`face_scope: roi`, default). The stricter
  `face_scope: frame` drops the frame for a face anywhere. Detector: YuNet (small CNN bundled in
  `src/smartbin_vision/assets/`, MIT). Measured 2026-11-30: finds 99.3 % of faces
  (Olivetti, 400 faces) with 0.5 % false alarms on TrashNet paper. The old Haar cascade
  found only 90 % of faces and raised false alarms on 10.9 % of paper images, so a sheet of
  paper in view blocked the pipeline. Haar stays available as `face_detector: haar`.
- **No image leaves the subsystem**: `ClassificationResult` contains label, confidence and
  timing only.
- **No audio, no video recording**: single still frames only.
- **Offline**: no image is sent to an external service.
- **Retention**: runtime images older than the limit are deleted automatically.

Information notice on the bin (aydınlatma, suggested text):
> "Bu kutudaki kamera yalnızca atık haznesinin içini görüntüler. Görüntüler sadece atık
> türünü belirlemek için kullanılır; kişisel veri kaydedilmez."

Dataset rule: when collecting photos, no hands with rings/tattoos, no faces, no
documents with names or ID numbers (e.g. a receipt or envelope used as "paper" must have
personal details removed or covered).

Own dataset in git (`data/own_dataset/`, from 17 Dec 2026): only photos of items on a plain
surface, no person, hand or room in view; converted to JPG, 640 px short side, all EXIF metadata
(location, device) removed; each photo checked by eye and with YuNet. Camera test images
(`runtime/`) and `data/raw/` stay out of git; a local git hook blocks every other image.

## 2. Licences (Law No. 5846 on Intellectual and Artistic Works)

| Item | Licence | Note |
|---|---|---|
| OpenCV 4.5+ | Apache 2.0 | free to use, keep the notice |
| YuNet face model (opencv_zoo) | MIT | bundled in `assets/`, notice in `assets/README.md` |
| PyTorch, torchvision | BSD-style | free to use |
| ONNX Runtime | MIT | free to use |
| Pretrained weights (ImageNet) | check model card | cite in the report |
| TrashNet (Thung & Yang, 2016) | MIT | cite github.com/garythung/trashnet |
| RealWaste (Single, Iranmanesh & Raad, 2023) | **CC BY-NC-SA 4.0** — the UCI page says CC BY 4.0 but the README inside the zip says CC BY-NC-SA 4.0; we follow the stricter one: non-commercial use only, derivatives under the same licence (checked 2026-12-01) | cite doi:10.24432/C5SS4G and *Information* 14(12):633; only Paper, Cardboard, Plastic, Metal used; 15 images with a face (FaceGuard scan) moved to `excluded_faces/` |
| Drinking Waste (Serezhkin, Kaggle `arkadiyhacks/drinking-waste-classification`; copy from Dataset Ninja) | **CC0 1.0** (public domain; LICENSE.md in the archive, checked 2026-12-02) | no attribution required, cited anyway; only aluminium can → metal, plastic bottle + plastic milk bottle → plastic (glass skipped); each labelled box cut as a square item crop (`scripts/import_drinking_waste.py`, max 1500 per class); 6 crops flagged by FaceGuard moved to `excluded_faces/` (all false alarms: can openings, milk-jug handles) |
| TACO (Proença & Simões, 2020; Zenodo 10.5281/zenodo.3587843, v1.0) | **CC BY 4.0** (Zenodo record, checked 2026-12-02) — but some photos are tagged ODbL (OpenLitterMap) in `annotations.json`: **those 139 photos are not used** | cite arXiv:2003.06975; caps / lids / cans → plastic or metal, many kinds of plastic → plastic, and (17 Dec) cartons incl. drink cartons → paper (paper cups left out), as square item crops (`scripts/import_taco.py`); only the needed photos downloaded from the dataset's own image server; crops flagged by FaceGuard moved to `excluded_faces/` (one cap with a printed cartoon face; the 201 carton crops: none) |
| Other public waste datasets (Kaggle, …) | **check each dataset's licence page before use** | cite in references; some Kaggle sets forbid redistribution |
| Ultralytics YOLO | AGPL-3.0 | avoided on purpose: AGPL would force the whole project open-source if distributed |

## 3. Responsible design notes for the final report
- The model can be wrong; the metal sensor acts as a second check and "uncertain" items
  are not forced into a bin.
- Accuracy is reported per class with a confusion matrix, not only as one number.
- Known weaknesses (glossy paper, coated cups, transparent plastics) are documented.
