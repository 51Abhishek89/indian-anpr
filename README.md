# indian-anpr

Automatic number plate recognition for Indian vehicles. Work in progress: see
[docs/PROGRESS.md](docs/PROGRESS.md) and [docs/DATA.md](docs/DATA.md).

## Setup (Windows PowerShell, Python 3.12)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
pip install --no-deps -e .
python scripts/download_data.py        # needs a configured Kaggle CLI
python scripts/make_splits.py          # evaluation splits
python scripts/build_pool.py           # permissive training pool
pytest -q
```

## Results

### Classical baseline (Phase 1)

Contour candidates (Canny, adaptive threshold and morphology), then a HOG + SVM
verifier. IoU threshold 0.5. Brackets are 95% confidence intervals from a group
bootstrap. Latency is one CPU thread (AMD Ryzen 5 5500U), file decoding not
timed. Source: `results/classical_detection.json`.

| Set (images / boxes / groups) | Verifier | Detection rate | Precision | Recall | FP per image | ms per image p50 / p95 |
|---|---|---|---|---|---|---|
| saisirishan test (main) (1400 / 1400 / 712) | none | 0.131 (0.093 to 0.196) | 0.013 (0.009 to 0.020) | 0.131 (0.093 to 0.196) | 9.87 (9.80 to 9.91) | 106 / 456 |
| saisirishan test (main) (1400 / 1400 / 712) | HOG + SVM | 0.734 (0.681 to 0.789) | 0.836 (0.812 to 0.860) | 0.734 (0.681 to 0.789) | 0.14 (0.12 to 0.17) | 254 / 591 |
| deepakat (one camera) (160 / 260 / 35) | none | 0.000 (0.000 to 0.000) | 0.000 (0.000 to 0.000) | 0.000 (0.000 to 0.000) | 10.00 (10.00 to 10.00) | 418 / 498 |
| deepakat (one camera) (160 / 260 / 35) | HOG + SVM | 0.194 (0.097 to 0.262) | 0.240 (0.179 to 0.306) | 0.119 (0.059 to 0.169) | 0.61 (0.36 to 0.79) | 579 / 678 |
| tkm (val) (115 / 233 / 9) | none | 0.061 (0.000 to 0.087) | 0.006 (0.000 to 0.009) | 0.030 (0.000 to 0.044) | 9.94 (9.91 to 10.00) | 611 / 738 |
| tkm (val) (115 / 233 / 9) | HOG + SVM | 0.417 (0.237 to 0.597) | 0.781 (0.712 to 0.903) | 0.245 (0.129 to 0.374) | 0.14 (0.05 to 0.20) | 768 / 894 |
| saisirishan val (used for tuning) (246 / 246 / 150) | none | 0.130 (0.072 to 0.232) | 0.013 (0.007 to 0.023) | 0.130 (0.072 to 0.232) | 9.87 (9.77 to 9.93) | 99 / 470 |
| saisirishan val (used for tuning) (246 / 246 / 150) | HOG + SVM | 0.764 (0.707 to 0.825) | 0.825 (0.755 to 0.875) | 0.764 (0.707 to 0.825) | 0.16 (0.11 to 0.24) | 245 / 618 |

Notes:

- saisirishan labels one plate per image, so a correct detection of another plate
  counts as a false positive. Precision there is a lower bound.
- Settings were chosen on saisirishan val only. Nothing was trained on
  saisirishan, tkm or deepakat.
- Latency was measured on a laptop with other programs open and little free
  memory. Treat it as indicative.

One val image was removed after the hand label check flagged its box; settings
were not retuned and the test sets were not rerun.

Missed images on val (58 of 246), from `results/classical_failures.json`.
23 of the missed plates are under 24 px tall in the original image.

| Cause | Missed images | Median plate height (px) |
|---|---|---|
| A good candidate existed, the SVM scored it below the threshold | 21 | 28.0 |
| Best candidate overlaps the plate but with IoU under 0.5 | 20 | 26.5 |
| No candidate near the plate | 10 | 62.0 |
| A larger or shifted box scored higher and NMS removed the good one | 7 | 20.0 |

#### Why tkm and deepakat are lower

Per-plate analysis of the frozen detector (`results/classical_domain_gap.json`).

| | saisirishan val | tkm | deepakat |
|---|---|---|---|
| Plates per image | 1.00 | 2.03 | 1.62 |
| Median plate height x width (px, working scale) | 32 x 98 | 40 x 63 | 18 x 39 |
| Median plate share of image area | 1.74% | 0.36% | 0.11% |
| Boxes narrower than 2.5:1 (mostly two-line) | 19% | 85% | 67% |
| Candidate recall (localiser) | 0.88 | 0.65 | 0.26 |
| Plates rejected by the SVM | 9% | 41% | 12% |
| Recall, boxes under 2.5:1 | 0.57 | 0.20 | 0.05 |
| Recall, boxes 2.5:1 and wider | 0.81 | 0.50 | 0.26 |

- tkm is mostly two-wheelers with two-line plates, often tilted, several per
  image. The SVM, with a wide 4:1 HOG window, rejects many of them.
- deepakat is a roadside camera: plates are far smaller, and the contour
  localiser finds no usable box for most of them.
- These are associations seen in the data, not controlled experiments.

### Deep detector (Phase 2)

YOLO26, trained on Open Images plates and Gujarat only (4944 images), 30 epochs.
Models and settings were chosen on saisirishan val only, by a rule fixed before
training: a more expensive run or a variant must win by more than 0.01 val
mAP50-95.

Size and input resolution (Colab, `results/detector/summary.json`):

| Run | val mAP50-95 | tkm val mAP50-95 |
|---|---|---|
| n640 | 0.734 | 0.332 |
| n960 | 0.715 | 0.351 |
| s640 | 0.743 | 0.327 |
| s960 | 0.741 | 0.330 |

Augmentation ablation on n640 (Kaggle, `results/detector/ablation.json`):

| Run | val mAP50-95 | change against control | tkm val mAP50-95 |
|---|---|---|---|
| n640_grid (reference) | 0.734 | not compared | 0.332 |
| n640_control | 0.744 | +0.000 | 0.302 |
| n640_no_mosaic | 0.736 | -0.008 | 0.319 |
| n640_no_colour | 0.720 | -0.024 | 0.302 |
| n640_tilt | 0.676 | -0.068 | 0.370 |

- No variant beat the control, so the final model is n640 with default
  augmentation (the control run's `best.pt`).
- The same n640 configuration scored 0.010 higher on Kaggle than on Colab
  (different torch versions). That is about the size of the margin, and each run
  has one seed, so differences of 0.01 are not evidence.
- Tilt augmentation lost on saisirishan val but gained on tkm (mostly two-wheelers).
  It was not adopted, because selection uses saisirishan val only.

### Classical against deep detector

IoU threshold 0.5, 95% group bootstrap intervals. Each detector uses the
confidence threshold chosen on saisirishan val (YOLO: 0.45). The YOLO numbers
come from the exported ONNX file run through the app's code. Its test sets were run
once. Sources: `results/classical_detection.json`, `results/yolo_detection.json`.

| Set (images / boxes / groups) | Detector | Detection rate | Precision | Recall | FP per image | AP50 | AP50-95 |
|---|---|---|---|---|---|---|---|
| saisirishan test (main) (1400 / 1400 / 712) | HOG + SVM | 0.734 (0.681 to 0.789) | 0.836 (0.812 to 0.860) | 0.734 (0.681 to 0.789) | 0.14 (0.12 to 0.17) | not computed | not computed |
| saisirishan test (main) (1400 / 1400 / 712) | YOLO26n | 0.956 (0.932 to 0.973) | 0.956 (0.940 to 0.970) | 0.956 (0.932 to 0.973) | 0.04 (0.03 to 0.06) | 0.981 (0.971 to 0.986) | 0.734 (0.716 to 0.749) |
| deepakat (one camera) (160 / 260 / 35) | HOG + SVM | 0.194 (0.097 to 0.262) | 0.240 (0.179 to 0.306) | 0.119 (0.059 to 0.169) | 0.61 (0.36 to 0.79) | not computed | not computed |
| deepakat (one camera) (160 / 260 / 35) | YOLO26n | 0.406 (0.338 to 0.535) | 0.478 (0.414 to 0.605) | 0.254 (0.208 to 0.333) | 0.45 (0.32 to 0.52) | 0.201 (0.155 to 0.316) | 0.036 (0.024 to 0.064) |
| tkm (val) (115 / 233 / 9) | HOG + SVM | 0.417 (0.237 to 0.597) | 0.781 (0.712 to 0.903) | 0.245 (0.129 to 0.374) | 0.14 (0.05 to 0.20) | not computed | not computed |
| tkm (val) (115 / 233 / 9) | YOLO26n | 0.896 (0.838 to 0.952) | 0.848 (0.801 to 0.917) | 0.597 (0.490 to 0.737) | 0.22 (0.11 to 0.30) | 0.692 (0.614 to 0.805) | 0.306 (0.225 to 0.428) |
| saisirishan val (used for tuning) (246 / 246 / 150) | HOG + SVM | 0.764 (0.707 to 0.825) | 0.825 (0.755 to 0.875) | 0.764 (0.707 to 0.825) | 0.16 (0.11 to 0.24) | not computed | not computed |
| saisirishan val (used for tuning) (246 / 246 / 150) | YOLO26n | 0.972 (0.938 to 0.991) | 0.964 (0.943 to 0.990) | 0.972 (0.938 to 0.991) | 0.04 (0.01 to 0.06) | 0.979 (0.963 to 0.994) | 0.737 (0.706 to 0.760) |

- On the main test set the deep detector is better on every measure shown, and the
  intervals do not overlap.
- On deepakat it is still poor: it finds about a quarter of the plates. Plates there
  are very small. The false positive intervals of the two detectors overlap.
- The ONNX export matches the PyTorch model on val and tkm: all 468 boxes paired at
  IoU 0.99 or more (`results/detector/onnx_check.json`).

CPU latency of the deep detector: TODO (needs a quiet machine).

OCR: TODO (not run yet).

## Demo

```powershell
python scripts/export_onnx.py --placeholder-ocr   # until a trained OCR model exists
uvicorn anpr.serve.api:create_app --factory --port 7860
```

The page shows which models are still placeholders.

**The online demo uses Gradio only** (a Hugging Face Gradio SDK Space,
`32Abhishek99/indian-anpr`). It has the page but no `/predict` or `/health`. The
FastAPI service above and the `Dockerfile` are for local use. Deployment:
`docs/DEPLOY.md`.

## Ethics and limitations

TODO (Phase 6). Number plates are personal data. This project trains only on public datasets
and does not redistribute their images. See `docs/DATA.md` for data roles, model
licences and limits.

### Licences

The code and the YOLO detector weights are AGPL-3.0 (`LICENSE`). OCR weights
trained on the Witvix data are non-commercial only (CC BY-NC 4.0,
`WEIGHTS_LICENSE.md`).

### Limitations from the reduced scope

These were dropped because of a deadline, not because of a result.

- No Indian two-wheeler boxes were added to detector training (Bapatla dropped),
  and there is no measurement of what adding corrected local data would change.
- No video: no tracking and no voting over frames.
- No INT8 quantisation, so no speed against accuracy trade-off for CPU use.
