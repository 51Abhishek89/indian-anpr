# Progress

## Current phase

**Phase 1 (classical baseline) is complete. Stopped at its checkpoint. Do not
start Phase 2 until the owner confirms.** Results: `README.md`,
`results/classical_*`. Failure gallery (local only):
`data/processed/failures/sheet.jpg`.

Phase 1 notes:

- SVM scoring uses one matrix multiplication (`detection/fast_svm.py`). On the 243
  val images compared, detections were identical to scikit-learn.
- The first final evaluation was stopped by the system for low memory. It was
  rerun with the same settings; `evaluate` now saves per image and resumes.
- Known mismatch: hard negatives were mined with the bilateral filter on; the
  setting chosen on val has it off.
- Perspective correction (`detection/rectify.py`) is tested but not part of the
  evaluated detector. It does not change the detection box; use it before OCR.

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

## Next steps

1. Owner confirms the checkpoint.
2. Phase 2 (Colab/Kaggle): YOLO nano and small on Open Images + Gujarat, export of
   the pool to YOLO format, Bapatla box proposals.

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
