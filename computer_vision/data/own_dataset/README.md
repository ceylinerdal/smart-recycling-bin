# Own dataset (P02 Smart Recycling Bin, vision subsystem)

Photos of real waste items taken by the team for training and testing the classifier.

```
own_dataset/<class>/<item>/<item>_<photo number>.jpg      class: paper / plastic / metal
```

One folder per **physical item**. `smartbin prepare` keeps all photos of one item in the same
split (train / val / test), so the test set never shows an item seen in training.

## Version 1 (17 Dec 2026): 49 photos, 10 items

| Class | Items (photos) |
|---|---|
| metal | cocacola_kutu (5), ezik_lipton_kutu (5, crushed can), lipton_kutu (6), redbull_kutu (5) |
| paper | burusuk_kagit (2, crumpled paper), majezik_kutu (4, medicine box), sut_karton (5, milk carton), visne_nektari_karton (6, juice carton) |
| plastic | su_sisesi (9, water bottle, also crushed), sprey_sisesi (2, spray bottle) |

Drink cartons count as **paper** (team decision, 17 Dec). The same items are used in the demo,
so accuracy for the report is measured only on items that are in the test split.

## How the photos were taken
- iPhone, item alone on a plain white sheet, seen from above or at an angle; several angles
  per item, no hands, no people, no room in view.
- Processed before adding: converted to JPG, resized to 640 px on the short side, **all EXIF
  metadata removed** (no location, no device data), checked by eye and with the YuNet face
  detector (0 faces).

## Privacy and licence
- Only photos of items. Camera test images (`runtime/`) and `data/raw/` never go to git.
- Photos taken by the project team for XXX497 Engineering Design, Istanbul Okan University,
  2026; licence CC BY 4.0.

## Using it
```bash
smartbin prepare data/external/trashnet/dataset-resized data/external/realwaste/realwaste-main/RealWaste \
  data/external/drinking_waste/DrinkingWaste data/external/taco/TACO data/own_dataset
smartbin evaluate --source own_dataset
```
