# Progress

## Current phase

**Phase 1 is approved and frozen (no retuning: its test results have been seen).
Phase 2 is prepared. No training has been run. Waiting for the owner to run the
Colab trial.**

Open item from Phase 1: rerun the timing with at least 1.5 GB free:
`python scripts/benchmark_latency.py classical` writes `results/latency.json`.
The timings in `classical_detection.json` were taken with little free memory.

## Phase 2 design (fixed before training)

| Item | Choice |
|---|---|
| Models | YOLO26 nano and small, 640 and 960 (`configs/detector.yaml`) |
| Training data | Open Images train + Gujarat (4944 images, 7021 boxes) |
| Epochs | 60, patience 15, batch 16, seed 42 |
| Best epoch and early stopping | saisirishan val |
| Selection | saisirishan val mAP50-95; a costlier run must win by more than 0.01 |
| Ablation on the grid winner | no mosaic; no colour jitter; rotation and perspective |
| Test sets | local, once: `scripts/evaluate_detector.py` |
| Latency | `scripts/benchmark_latency.py`, same laptop and method for both detectors |
| Ultralytics | 8.4.233 (two weeks old at pinning; analytics turned off) |

deepakat failures were inspected (analysis the owner asked for). The grid and
selection rule do not use it. The tilt variant is motivated by tkm, a val set.

## Colab steps

1. `git push` (the notebook clones the public repo).
2. Open `https://colab.research.google.com/github/51Abhishek89/indian-anpr/blob/main/notebooks/02_train_detector_colab.ipynb`.
3. Runtime: T4 GPU. Add secret `KAGGLE_API_TOKEN` and allow notebook access.
4. Run down to the trial cell. Send the printed hour estimates back before
   running the grid.

## After training (local)

1. Unzip `phase2_results.zip`; copy `detector.pt` to `weights/`, `summary.json`
   and `trial.json` to `results/detector/`.
2. `python scripts/evaluate_detector.py --weights weights/detector.pt --imgsz N`
3. `python scripts/benchmark_latency.py yolo --weights weights/detector.pt --imgsz N --conf C`
4. Still to do in Phase 2: ONNX export, INT8 latency, Bapatla box proposals for
   the owner to correct, retrain and report the change.

## Owner decisions (2026-12-26)

| Decision | Note |
|---|---|
| Publish only models trained on permissive data | saisirishan is never trained on. |
| saisirishan val for tuning; old train + test as detection test (1402) | No group is in both (`results/split_summary.json`). |
| Main OCR test: the old 223 test plates, after hand check | |
| deepakat reported separately | One camera. |
| Witvix for OCR training only; OCR weights non-commercial | |
| No box drawing tool now | Phase 2: YOLO proposes Bapatla boxes, owner corrects, retrain, report the change. |
| 95% confidence intervals by resampling groups | `src/anpr/metrics.py` |
| Replace real plates in tests, no history rewrite | Commit `3635d2d`, already pushed, still has 4. |
| Delete the bundled `best.pt` unopened | Done. `scripts/download_data.py` deletes such files. |
| Hand-check val and test labels | In progress by the owner. |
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

1. Add an AGPL-3.0 `LICENSE` file before the demo goes public? (`docs/DATA.md`)
2. An empty file named `python` may still be in the repo root, untracked.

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
