# Progress

## Current phase

Phase 0 (setup and data) is complete. **Waiting for the owner to confirm before
Phase 1.**

## Done

- Package in `src/anpr/`, configs, scripts, tests, ruff, pre-commit, CI workflow.
- Dataset audit, choice, label review, de-duplication, group splits.
- EDA notebook `notebooks/01_eda.ipynb`, charts in `results/eda/`.
- CI has not run on GitHub yet (nothing pushed).

## Decisions

| Decision | Reason |
|---|---|
| Use saisirishan only | Only candidate audited with boxes and text. See `docs/DATA.md`. |
| Reject kedarsai | Heavy duplication, pseudo-labels, no text. |
| pHash threshold 10 | Checked by eye; prefer over-merging to leaking. |
| Group by video, plate text, content, pHash | No single rule catches all related images. |
| Split 70/15/15 by group, stratified by source | Each source appears in every split. |
| Splits store MD5 only | No plate numbers or licensed content in git. |
| No dataset images in git | CC BY-NC-ND 4.0. |
| `.gitignore` `data/` changed to `/data/` | The old pattern also ignored `src/anpr/data/`. |

## Open questions for the owner

1. Is the NC-ND licence acceptable? Failure galleries (Phase 1 onwards) would stay
   local, and demo example images must come from elsewhere.
2. Will you hand-check the val and test text labels (494 images) before Phase 3?
3. Do you want an external test set (DataCluster sample or your own photos of
   vehicles) to measure generalisation? It needs a licence and privacy check.
4. An empty file named `python` is in the repo root, untracked. Delete it if it
   was created by mistake.
5. `CLAUDE.md` has an uncommitted edit of yours. It was left out of the Phase 0
   commit.

## Next steps (Phase 1, classical baseline, CPU only)

1. Add `scikit-learn` and `mlflow` (pinned).
2. Contour-based localiser; set aspect and area limits from
   `results/eda/train_box_quantiles.csv` (train only).
3. HOG + SVM verifier: positives from train boxes, negatives from train
   background; group cross-validation using the `group` column.
4. Tune on val. Report detection rate at IoU >= 0.5, precision, recall, false
   positives per image, ms per image. Skip the 2 `box_valid = False` images.
5. Gallery of 20 failures grouped by cause, saved under `data/processed/`.
6. Keep test untouched until the final report of the phase.

## How to resume

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
pip install --no-deps -e .
python scripts/download_data.py
python scripts/make_splits.py
pytest -q
```
