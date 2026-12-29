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

Deep detector and OCR: TODO (not run yet).

## Demo

```powershell
python scripts/export_onnx.py --placeholder-ocr   # until a trained OCR model exists
uvicorn anpr.serve.api:create_app --factory --port 7860
```

The page shows which models are still placeholders. Deployment: `docs/DEPLOY.md`.

## Ethics and limitations

TODO (Phase 6). Number plates are personal data. This project trains only on public datasets
and does not redistribute their images. See `docs/DATA.md` for data roles, model
licences (including AGPL-3.0 for the YOLO detector) and limits.

### Limitations from the reduced scope

These were dropped because of a deadline, not because of a result.

- No Indian two-wheeler boxes were added to detector training (Bapatla dropped),
  and there is no measurement of what adding corrected local data would change.
- No video: no tracking and no voting over frames.
- No INT8 quantisation, so no speed against accuracy trade-off for CPU use.
