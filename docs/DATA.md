# Data

Decided by the owner on 2026-12-26: train published models on permissively
licensed data only. The comparison behind this is in `DATA_LICENCE_OPTIONS.md`.
Numbers come from the files named next to each table.

## Roles

| Dataset | Licence (as stated) | Role |
|---|---|---|
| Open Images, plate class, train | images CC BY 2.0, boxes CC BY 4.0 | detector training |
| Open Images, plate class, validation | same | detector pretraining validation (Phase 2) |
| Gujarat (paneraghanshyam) | Apache 2.0 | detector training |
| Bapatla (Zenodo 13954136), `y` series only | CC BY 4.0 | not used (dropped 2026-12-29) |
| Witvix truck sample | CC BY-NC 4.0 | OCR training only, never the detector |
| tkm (tkm22092) | CC0 1.0 | validation |
| deepakat | CC0 1.0 | one-camera test, reported separately |
| saisirishan val | CC BY-NC-ND 4.0 | tuning; never trained on |
| saisirishan old train + old test | same | detection test |
| saisirishan old test | same | main OCR test, after hand-checking |

Not used: kedarsai, DataCluster (conflicting licence), Mendeley IURS (web
scraped), Indian_LPR (not released).

### Permissive pool (`results/pool_summary.json`)

| Source / role | Images | Boxes | Plate texts | Groups |
|---|---|---|---|---|
| openimages / train | 4590 | 6663 | 0 | 4581 |
| openimages / val_pretrain | 629 | 855 | 0 | 629 |
| gujarat / train | 354 | 358 | 0 | 5 |
| bapatla / unboxed | 856 | 0 | 832 | 526 |
| witvix / ocr_train | 469 | 588 | 588 | 469 |
| tkm / val | 115 | 233 | 0 | 9 |
| deepakat / test_one_camera | 160 | 260 | 0 | 35 |

Open Images photos with a rotation flag, "group of" boxes or drawings are left
out. 5 pool images that look like a saisirishan image were removed. No group
holds both a training and an evaluation image.

### saisirishan, evaluation only (`results/split_summary.json`)

| Set | Images | Usable boxes | Valid text | Groups |
|---|---|---|---|---|
| val (tuning) | 247 | 246 | 211 | 151 |
| test (detection) | 1402 | 1400 | 1328 | 712 |
| OCR test (inside test) | 247 | 247 | 223 | 152 |

No group, near-duplicate pair, plate text or video is in both val and test.

After the hand check (`results/ocr_labels_summary.json`), the OCR test has 245
plates with text (224 in a valid format) and val has 236 (224 valid). The table
above shows the counts before the check.

## Model licences

| Artefact | Licence | Why |
|---|---|---|
| Source code | AGPL-3.0 (`LICENSE`) | Chosen to match the detector |
| OCR weights trained on Witvix | CC BY-NC 4.0 (non-commercial), see `WEIGHTS_LICENSE.md` | Witvix is CC BY-NC 4.0 |
| YOLO detector (Phase 2) | AGPL-3.0 | Ultralytics terms, see below |
| HOG + SVM (Phase 1) | follows its data: attribution to Open Images and Gujarat | No NC or ND data used |

### Ultralytics AGPL-3.0

Ultralytics YOLO is licensed under AGPL-3.0, and Ultralytics states that this
also covers models trained with it. In practice:

- Anyone who receives the software or the weights may get the source under
  AGPL-3.0.
- AGPL adds a network clause: if people use a modified version over a network
  (our demo), they must be offered the corresponding source.
- So the application code that includes the detector should be public and
  AGPL-3.0 compatible. A closed commercial product would need an Ultralytics
  Enterprise licence.

The repository's code is licensed AGPL-3.0 (`LICENSE`, added 2026-12-29) and the
demo page links to the source. This is not legal advice.

## Attribution required on release

- Open Images: author and licence per image are saved to
  `data/raw/openimages/attribution.csv` by `scripts/download_open_images.py`.
  Google does not verify these licences.
- Bapatla: B. C. Mohan et al., "Number Plate Number Identification Dataset",
  https://doi.org/10.5281/zenodo.13954136
- Witvix: https://github.com/witvix/indian-truck-license-plates
- Gujarat: G. Ghanshyam and A. Ansari, Kaggle
  `paneraghanshyam/gujarat-vehicle-number-plates-yolo-ready`
- tkm and deepakat (CC0): credited as a courtesy.

## Bapatla box labelling (dropped)

The plan to propose Bapatla boxes, correct them and retrain was dropped on
2026-12-29 for time (`docs/PROGRESS.md`). Bapatla is not used for training.

## Fonts for synthetic plates

Bebas Neue, Share Tech Mono, Barlow Condensed and Fira Sans Condensed, all SIL
Open Font License 1.1, downloaded from google/fonts at a pinned commit by
`scripts/download_fonts.py`. They are not committed.

EasyOCR (code and its English models) is Apache 2.0; Tesseract is Apache 2.0.

## Evaluation

- 95% confidence intervals resample whole groups, not images, because frames of
  one video or burst are related.
- deepakat is one highway camera. It is reported on its own and is not the main
  result.
- tkm has only 9 groups, so its intervals are rough.

## saisirishan: what was checked

Automatic checks (`results/dataset_audit.json`):

- 2 images without a label file, 1 label file without an image.
- 47 exact duplicate groups with the same text and slightly different boxes. One
  copy is kept.
- 4 files where the XML size differs from the image. Two have misplaced boxes and
  are excluded from detection (`configs/data.yaml`).
- One image needs its EXIF rotation applied.
- 113 of 1696 text labels do not match an Indian registration format.

Manual review of 200 random images (`results/label_review_summary.json`), done by
Claude from enlarged crops and not by a human: 188 ok, 7 text wrong, 5
unreadable, 0 box wrong. The owner is hand-checking val and the OCR test with
`scripts/check_labels.py`.

Only one plate per image is labelled, although some images show more. A detector
that finds an unlabelled plate is counted as a false positive, so precision on
this set is a lower bound.

CC BY-NC-ND 4.0 does not allow distributing adapted copies, so no image or crop
from this set is committed or used in a demo.

Attribution: "Indian vehicle license plate dataset" by saisirishan and
collaborators, https://www.kaggle.com/datasets/saisirishan/indian-vehicle-dataset

## Near-duplicates

64-bit DCT perceptual hash. On saisirishan
(`results/eda/near_duplicates_by_distance.csv`):

| Hamming distance | Pairs | Share with identical text |
|---|---|---|
| 0 to 8 | 60 | 1.000 |
| 10 | 35 | 0.914 |
| 12 | 77 | 0.714 |
| 14 | 166 | 0.494 |
| 16 | 633 | 0.139 |

Threshold used: 10. Missing a true duplicate leaks; merging two unrelated images
only makes a group bigger.

## Limits

- Real text for OCR training is mostly Andhra Pradesh two-wheelers and trucks.
  Synthetic data will carry most of the weight.
- Most detector training boxes are from Open Images and mostly not Indian.
- The test set is saisirishan, with its web-scrape bias and state bias (727
  labels from Maharashtra, `results/eda/state_counts.csv`).
- No night, blur or distance labels.
- Bapatla selection rests on file metadata and inspection, not on a statement
  from its authors.
