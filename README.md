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

TODO: no model has been trained or evaluated yet.

## Ethics and limitations

TODO (Phase 6). Number plates are personal data. This project trains only on public datasets
and does not redistribute their images. See `docs/DATA.md` for data roles, model
licences (including AGPL-3.0 for the YOLO detector) and limits.
