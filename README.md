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
python scripts/make_splits.py
pytest -q
```

`python scripts/audit_datasets.py` also needs the rejected dataset:
run `python scripts/download_data.py --all` first.

## Results

TODO: no model has been trained or evaluated yet.

## Ethics and limitations

TODO (Phase 6). Number plates are personal data. This project uses public
datasets only and does not redistribute their images. See `docs/DATA.md` for the
licence and data limits.
