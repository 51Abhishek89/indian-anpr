# Progress

## Current phase

Phase 0 follow-up is complete. **Stopped. Do not start Phase 1** until the owner
decides the data question below and confirms.

## Done

- Package in `src/anpr/`, configs, scripts, tests, ruff, pre-commit, CI workflow.
- Dataset audit, choice, label review, de-duplication, group splits.
- EDA notebook `notebooks/01_eda.ipynb`, charts in `results/eda/`.
- CI has not run on GitHub yet (nothing pushed).
- Licence search and audit of alternatives: `docs/DATA_LICENCE_OPTIONS.md`.
- Label checking tool: `scripts/check_labels.py` (tested by script, not yet used
  by the owner).
- CLAUDE.md rule 9 now allows the owner's own photos for private evaluation.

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
| Owner: NC-ND is not acceptable for the released model | Public demo with published weights is required. |
| Owner: will hand-check val and test text labels before Phase 3 | Removes label noise from OCR metrics. |
| Owner: will take 50 to 100 vehicle photos | External test set, private, in `data/private/`. |
| Label checks stored in `data/labels/`, not committed | They contain plate numbers. Back the file up. |

## Open question for the owner (blocks Phase 1)

Accept the recommendation in `docs/DATA_LICENCE_OPTIONS.md`?

- Train released models only on Open Images, tkm, gujarat, deepakat, the Bapatla
  `y` series and synthetic data.
- Keep saisirishan as a local benchmark only.
- Draw boxes on about 830 Bapatla images (owner time).
- Sub-question: is a non-commercial release acceptable? If yes, witvix could also
  be trained on.

Also open: an empty file named `python` is in the repo root, untracked.

## Owner tasks

1. Hand-check labels (can be done now; saisirishan val and test stay in use as a
   benchmark whichever option is chosen):

   ```powershell
   python scripts/check_labels.py
   python scripts/check_labels.py --summary
   ```

2. Take 50 to 100 vehicle photos into `data/private/`. Vary distance, angle, night
   and day. Do not reuse the same vehicle many times. They are not needed until
   Phase 3 or 4.

## Next steps after the decision

If the switch is accepted (Phase 0b, before Phase 1):

1. Download scripts for Open Images plate images with per-image attribution, and
   for the Zenodo archive with its MD5 check.
2. Index all permissive sources; de-duplicate across sources and against
   saisirishan.
3. New group splits (group by source, video, plate text, hash).
4. Box annotation tool for the Bapatla `y` series.
5. New EDA, then Phase 1 (contour localiser, HOG + SVM, CPU only; add
   `scikit-learn` and `mlflow`).

If it is rejected: start Phase 1 on the existing splits, and publish no weights.

## How to resume

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
pip install --no-deps -e .
python scripts/download_data.py
python scripts/make_splits.py
pytest -q
```
