# Progress

## Current phase

**The deep detector is selected, evaluated on test and in the app. Waiting: the
Phase 3 OCR runs on Kaggle and the owner's first Space build.** OCR in the app is
still a labelled placeholder. The OCR test set has not been run. Phase 1 is
approved and frozen. Deadline: 2026-12-31.

Open item from Phase 1: rerun the timing with at least 1.5 GB free:
`python scripts/benchmark_latency.py classical`.

## Phase 2 results (2026-12-29)

- Ablation (`results/detector/ablation.json`): no variant beat `n640_control` by
  more than 0.01. Final weights: the control's `best.pt`, copied to
  `weights/detector.pt` (not committed). Kaggle output is in `data/kaggle_ablation/`.
- Confidence threshold 0.45, best F1 on val (`results/detector/val_threshold.json`).
- ONNX parity on val and tkm: `results/detector/onnx_check.json`. It found that the
  app mapped boxes back with the nominal scale instead of the applied one; fixed
  before the test run.
- Detector test sets run once (`results/yolo_detection.json`). **Do not rerun or
  retune the detector.**
- Main test recall 0.956 against 0.734 classical; deepakat 0.254 against 0.119.
- TODO: `python scripts/benchmark_latency.py yolo --weights weights/detector.pt
  --imgsz 640 --conf 0.45` with at least 1.5 GB free. It times the PyTorch
  model, not the ONNX file.

## Phase 5 (2026-12-29)

| Item | State |
|---|---|
| Pipeline | detect, crop, clean, read, correct (`src/anpr/serve/`), ONNX Runtime on CPU |
| API and page | FastAPI `/predict`, `/health`; Gradio at `/`; classical against YOLO |
| Detector | YOLO26n ONNX (`weights/detector.onnx`); classical HOG+SVM kept for comparison |
| OCR | **placeholder**: untrained CRNN until `weights/ocr.onnx` exists |
| "Not sure" | confidence below 0.5, or not an Indian format, or placeholder OCR. detector confidence 0.45 from val. **TODO: set 0.5 from val once OCR exists** |
| Uploads | never kept (`docs/DEPLOY.md`) |
| Deploy | Gradio SDK Space on ZeroGPU (`32Abhishek99/indian-anpr`), since Docker and CPU Basic Spaces need a paid plan (2026-12-30). Gradio only; FastAPI and Docker are for local use. Models stay on CPU. Steps in `docs/DEPLOY.md` |
| Not tested | the Docker image (no Docker here) and the Space on ZeroGPU (`space/app.py` was run locally) |

## Scope cut on 2026-12-29 (time decision)

Dropped because of the 31 December deadline, not because of any result:

| Dropped | Effect (also a limitation for the README) |
|---|---|
| Bapatla detector training | No Indian two-wheeler boxes were added to detector training. |
| Box correction and retraining | No measured before/after for adding local data. |
| Video | No tracking or per-vehicle voting; only single images are evaluated. |
| INT8 quantisation | CPU latency is reported without INT8; no speed/accuracy trade-off. |

Bapatla plate texts are not used for OCR training either (the images have no
boxes).

## Phase 3 design

| Item | Choice |
|---|---|
| Synthetic data | `src/anpr/ocr/synth.py`, settings in `configs/ocr.yaml`; five SIL OFL fonts from google/fonts |
| Leakage | Kaggle excludes every saisirishan plate text. Hand-corrected val/test texts stay local; `scripts/check_synth_leak.py` regenerates the whole stream: 0 collisions (`results/ocr_synth_leak_check.json`) |
| Two-line plates | Crops with width/height below 2.7 are cut at the emptiest middle row and placed side by side |
| Model | CRNN + CTC, 32x192 grayscale |
| Runs | synthetic only; synthetic + Witvix (588 crops, 10% of samples), both from scratch |
| Epoch choice | val, hand-checked labels, locally (`scripts/select_crnn.py`) |
| Comparison | `scripts/evaluate_ocr.py`: preprocessing variants and format correction, chosen on val |
| Scores | exact match and CER on all readable plates, 95% group bootstrap |
| Crops | ground truth boxes (OCR alone; end to end is Phase 4) |

Synthetic fonts only approximate the Indian high security plate font.

## Phase 3 steps (owner)

1. Review `results/ocr_synthetic_samples.jpg`.
2. `git push`. On Kaggle import
   `https://github.com/51Abhishek89/indian-anpr/blob/main/notebooks/03_train_ocr_kaggle.ipynb`,
   set T4, Internet on, attach `KAGGLE_API_TOKEN`. Set `TRIAL_ONLY = True`, run all,
   read the estimate. Then `False` and Save Version > Save & Run All.
3. Unzip `ocr_output.zip` into `data/kaggle_ocr/`.
4. Locally:

```powershell
winget install -e --id UB-Mannheim.TesseractOCR
pip install --no-deps -r requirements-ocr.txt
python scripts/select_crnn.py --run-dir data/kaggle_ocr/ocr/synth --run synth
python scripts/select_crnn.py --run-dir data/kaggle_ocr/ocr/synth_witvix --run synth_witvix
python scripts/evaluate_ocr.py --engine tesseract
python scripts/evaluate_ocr.py --engine easyocr
python scripts/evaluate_ocr.py --engine crnn --name crnn_synth --weights weights/crnn_synth.pt
python scripts/evaluate_ocr.py --engine crnn --name crnn_synth_witvix --weights weights/crnn_synth_witvix.pt
```

The test set is run once, later, by adding `--part ocr_test --confirm-test`.

## Decisions on 2026-12-29

- Colab hit its GPU limit during the ablation, so all three ablation runs are done
  from scratch on Kaggle (`notebooks/02_ablation_kaggle.ipynb`). Partial Colab
  ablation runs are not used.
- n640 is rerun on Kaggle first, as the control. The three variants are compared
  with it and the 0.01 margin is applied to it. The Colab n640 result is shown for
  reference only. n640 stays the grid winner whatever the control scores.
- If no variant beats the control by more than 0.01, the final weights are the
  control's `best.pt`, not the Colab run's.
- Same data, seed, batch, epochs, Ultralytics 8.4.233 and one T4 as the grid.
  torch and other libraries may differ from Colab; the table prints versions.
- The grid results are in `results/detector/summary.json`. s640 was 0.0095 above
  n640 on val mAP50-95, inside the margin.

## Kaggle steps (ablation)

1. Grid `summary.json` is in `results/detector/` (done).
2. `git push`.
3. On Kaggle: Create > New Notebook > File > Import Notebook > Link, and paste
   `https://github.com/51Abhishek89/indian-anpr/blob/main/notebooks/02_ablation_kaggle.ipynb`.
4. Settings: Accelerator GPU T4 x2, Internet on. Add-ons > Secrets: attach
   `KAGGLE_API_TOKEN`. Add no input datasets.
5. Save Version > Save & Run All (Commit).
6. When it has finished, download the version's output into `data/kaggle_ablation/`.

## Decisions on 2026-12-27

- **30 epochs for every grid and ablation run** (was 60). Decided from GPU time
  only, before any full run. Owner-reported trial estimates for 60 epochs, in
  hours: n640 1.62, n960 2.65, s640 1.86, s960 3.06. `trial.json` (on Drive) is
  still to be copied to `results/detector/`.
- All 494 labels hand-checked: 451 ok, 30 corrected, 12 unreadable, 1 bad box.
  Corrections go to OCR labels (`scripts/apply_label_checks.py`). They do not
  change groups or split membership.
- The bad box is a **val** image. It is excluded from detection evaluation (val
  now 246). Phase 1 val results were recomputed with the same settings; test
  results are unaffected. On inspection by the assistant the box looks correct
  and the original text was what was wrong; owner to confirm the exclusion.

## Phase 2 design (fixed before training)

| Item | Choice |
|---|---|
| Models | YOLO26 nano and small, 640 and 960 (`configs/detector.yaml`) |
| Training data | Open Images train + Gujarat (4944 images, 7021 boxes) |
| Epochs | 30, patience 15, batch 16, seed 42 |
| Best epoch and early stopping | saisirishan val |
| Selection | saisirishan val mAP50-95; a costlier run must win by more than 0.01 |
| Ablation on the grid winner | no mosaic; no colour jitter; rotation and perspective |
| Test sets | local, once: `scripts/evaluate_detector.py` |
| Latency | `scripts/benchmark_latency.py`, same laptop and method for both detectors |
| Ultralytics | 8.4.233 (two weeks old at pinning; analytics turned off) |

deepakat failures were inspected (analysis the owner asked for). The grid and
selection rule do not use it. The tilt variant is motivated by tkm, a val set.

## Owner decisions (2026-12-26)

| Decision | Note |
|---|---|
| Publish only models trained on permissive data | saisirishan is never trained on. |
| saisirishan val for tuning; old train + test as detection test (1402) | No group is in both (`results/split_summary.json`). |
| Main OCR test: the old 223 test plates, after hand check | |
| deepakat reported separately | One camera. |
| Witvix for OCR training only; OCR weights non-commercial | |
| No box drawing tool now | Phase 2: YOLO proposes Bapatla boxes, owner corrects, retrain, report the change (dropped 2026-12-29). |
| 95% confidence intervals by resampling groups | `src/anpr/metrics.py` |
| Replace real plates in tests, no history rewrite | Commit `3635d2d`, already pushed, still has 4. |
| Delete the bundled `best.pt` unopened | Done. `scripts/download_data.py` deletes such files. |
| Hand-check val and test labels | Done, 494 of 494. |
| 50 to 100 own photos for private evaluation | Into `data/private/`. |

## Other decisions

| Decision | Reason |
|---|---|
| pHash threshold 10 for grouping and cross-source de-duplication | Checked by eye; prefer over-merging. |
| Skip rotated Open Images photos, "group of" and drawn boxes | Ambiguous orientation or unlabelled plates. |
| Groups: 30 s bursts (phone), 30 frame gaps (deepakat) | Unit for the bootstrap. |
| OpenCV pinned to 4.x | OpenCV 5 removed `HOGDescriptor`. Splits are unchanged. |
| Label checks in `data/labels/`, not committed | They contain plate numbers. Back the file up. |

## Owner tasks

```powershell
.\.venv\Scripts\python.exe scripts\check_labels.py
.\.venv\Scripts\python.exe scripts\check_labels.py --summary
```

After checking, rerun `python scripts/build_pool.py` so that corrected test plates
are also removed from OCR training data.

## Open questions

1. An empty file named `python` may still be in the repo root, untracked.

## How to resume

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
pip install --no-deps -e .
python scripts/download_data.py
python scripts/make_splits.py
python scripts/build_pool.py
python scripts/run_classical.py localiser
python scripts/run_classical.py train
python scripts/run_classical.py threshold
python scripts/run_classical.py evaluate
python scripts/run_classical.py gallery
pytest -q
```
