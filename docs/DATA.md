# Data

Licence alternatives for a public release: see `DATA_LICENCE_OPTIONS.md`.

All counts below come from `results/`. The files are named next to each table.

## Choice

Primary dataset: `saisirishan/indian-vehicle-dataset` (Kaggle).
Rejected: `kedarsai/indian-license-plates-with-labels`.

Source: `results/dataset_audit.json`.

| | saisirishan | kedarsai |
|---|---|---|
| Stated licence | CC BY-NC-ND 4.0 | CC0 1.0 |
| Image files | 1698 | 2083 |
| Unique images (MD5) | 1651 | 1132 |
| Boxes | 1696 | 2168 |
| Plate text labels | yes | no |

Why kedarsai was rejected:

- 951 groups of exact duplicates, so almost half the files are copies.
- No plate text, so it cannot be used for recognition.
- Its own description says most boxes were predicted by a YOLOv5 model trained on
  181 images and then checked by the author. These are pseudo-labels.
- The images come from Google Images, so the CC0 tag is doubtful: the uploader
  probably did not own the photos.

Why saisirishan was chosen: it has both a box and the plate text for each image,
and three different sources (OLX listings, Google Images, video frames).

Other datasets checked by description only, not downloaded or audited:

| Kaggle ref | Stated licence | Note |
|---|---|---|
| dataclusterlabs/indian-number-plates-dataset | CC0 1.0 | A public sample of a commercial set. Description mentions text labels. Possible external test set. |
| deepakat002/indian-vehicle-number-plate-yolo-annotation | CC0 1.0 | Video frames from one city. Boxes only. |
| sunrajbishnolia/license-plate-detection | other | Contains augmented copies, which risks leakage. |
| tkm22092/indian-number-plate-images | CC0 1.0 | Description says not all images are labelled. |
| paneraghanshyam/gujarat-vehicle-number-plates-yolo-ready | Apache 2.0 | 355 images from one campus. |

## Licence and what it restricts

CC BY-NC-ND 4.0 means: give attribution, no commercial use, and do not
distribute adapted material. This project therefore:

- never commits dataset images or crops, including in notebooks, failure
  galleries and the README;
- will not use dataset images as demo examples;
- commits only content hashes and aggregate statistics.

Open point: it is not settled whether trained weights count as adapted material.
Treat released weights as non-commercial, credit the dataset, and reconsider
before publishing them. This is not legal advice. The licence is also the
uploader's claim; the underlying OLX and Google photos belong to whoever took them.

Attribution: "Indian vehicle license plate dataset" by saisirishan and
collaborators, https://www.kaggle.com/datasets/saisirishan/indian-vehicle-dataset

## Label quality

Automatic checks (`results/dataset_audit.json`):

- 2 images without a label file, 1 label file without an image.
- 47 exact duplicate groups. All have the same text but slightly different boxes
  (the same photo labelled twice). One copy is kept.
- 4 files where the size written in the XML differs from the real image size.
  I looked at all four: the two Google images have visibly misplaced boxes and are
  excluded from detection (`configs/data.yaml`); the two OLX images are fine.
- One image needs its EXIF rotation applied. Without it the box appears to fall
  outside the image.
- 113 of 1696 text labels do not match an Indian registration format. Some are
  real unusual or trade plates, some are typing errors, some are car model names.

Manual review of 200 random images (`results/label_review_summary.json`,
verdicts in `results/label_review.csv`). The review was done by Claude looking at
enlarged crops, not by a human annotator, so treat it as a first pass.

| Verdict | Count |
|---|---|
| ok | 188 |
| text_wrong | 7 |
| unreadable | 5 |
| box_wrong | 0 |

Consequence: some OCR "errors" will really be label errors. Before Phase 3 the
validation and test text labels should be checked by hand.

## Near-duplicates

Perceptual hash (64-bit DCT) on every pair of images. Source:
`results/eda/near_duplicates_by_distance.csv`.

| Hamming distance | Pairs | Share with identical text |
|---|---|---|
| 0 to 8 | 60 | 1.000 |
| 10 | 35 | 0.914 |
| 12 | 77 | 0.714 |
| 14 | 166 | 0.494 |
| 16 | 633 | 0.139 |

Threshold used: 10. Sampled pairs at 10 showed the same car in nearby frames.
At 12 to 14 many pairs were unrelated cars with a similar viewpoint. Merging two
unrelated images only makes a group bigger; missing a true duplicate leaks.

## Splits

`scripts/make_splits.py`, seed 42. Images are linked into a group if they share
any of: file content, video number, plate text, or a perceptual hash distance of
10 or less. Whole groups go to one split, balanced per source.

Source: `results/split_summary.json`.

| Split | Images | Groups | Valid text | video | olx | google | Videos |
|---|---|---|---|---|---|---|---|
| train | 1155 | 560 | 1105 | 458 | 421 | 276 | 6 |
| val | 247 | 151 | 211 | 98 | 90 | 59 | 2 |
| test | 247 | 152 | 223 | 98 | 90 | 59 | 2 |

Zero near-duplicate pairs, plate texts or videos cross splits.

The split files in `splits/` hold the MD5 of each image, so they contain no plate
numbers or file names.

## Limits of this data

- Small: 1649 unique images.
- Strong state bias: 727 labels are from Maharashtra (`MH`); the next is 69
  (`results/eda/state_counts.csv`). OCR will see few examples of rare letters such
  as O, Z, X.
- Small plates: 31.6% of plates are under 24 px tall
  (`results/eda/small_plates.csv`).
- The video part of the test set is only two videos (`video6`, `video10`).
- Some files in `video_images/` are not named `videoN_frame`, so their source
  video is unknown. They are grouped only by plate text and hash.
- OLX photos from one seller could share a background without being caught.
- No night, blur or distance labels. Phase 2 slices will need a proxy (image
  brightness, sharpness, box height) or hand tagging.
