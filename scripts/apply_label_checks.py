"""Apply the hand checks to the OCR val and test labels.

Writes data/processed/ocr_labels.csv (not committed: it holds plate numbers) and
counts to results/ocr_labels_summary.json. Run after scripts/make_splits.py.

Usage: python scripts/apply_label_checks.py
"""

import json

import pandas as pd

from anpr.config import REPO_ROOT
from anpr.data.label_check import corrected_labels, load_checks


def main() -> None:
    processed = REPO_ROOT / "data" / "processed"
    index = pd.read_csv(processed / "index.csv", keep_default_na=False)
    checks = load_checks(REPO_ROOT / "data" / "labels" / "label_checks.csv")
    labels = corrected_labels(index, checks)
    labels.to_csv(processed / "ocr_labels.csv", index=False)
    summary = {
        part: {
            "images": len(rows),
            "verdicts": {k: int(v) for k, v in rows["verdict"].value_counts().items()},
            "with_text": int((rows["text"] != "").sum()),
            "with_valid_format_text": int(rows["text_valid"].sum()),
        }
        for part, rows in labels.groupby("part")
    }
    text = json.dumps(summary, indent=2)
    (REPO_ROOT / "results" / "ocr_labels_summary.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
