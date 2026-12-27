"""Storage and bookkeeping for hand-checking plate text labels."""

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from anpr.plates import is_indian_format, normalise_plate

COLUMNS = ["md5", "verdict", "text"]


@dataclass(frozen=True)
class Check:
    """Result of checking one label. `text` is empty when nothing is readable."""

    verdict: str  # ok, corrected, unreadable or bad_box
    text: str


def judge(original: str, entered: str, flag: str | None = None) -> Check:
    """Turn what the reviewer typed, or a flag button, into a Check."""
    if flag in ("unreadable", "bad_box"):
        return Check(flag, "")
    text = normalise_plate(entered)
    if not text:
        raise ValueError("Type the plate text, or mark it unreadable.")
    return Check("ok" if text == normalise_plate(original) else "corrected", text)


def load_checks(path: Path) -> dict[str, Check]:
    if not path.exists():
        return {}
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    return {row.md5: Check(row.verdict, row.text) for row in frame.itertuples()}


def save_checks(path: Path, checks: Mapping[str, Check]) -> None:
    """Write through a temporary file so an interrupted save loses nothing."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [(md5, c.verdict, c.text) for md5, c in checks.items()]
    temporary = path.with_suffix(".tmp")
    pd.DataFrame(rows, columns=COLUMNS).to_csv(temporary, index=False)
    os.replace(temporary, path)


def rows_to_check(index: pd.DataFrame) -> pd.DataFrame:
    """The val split (tuning) and the main OCR test."""
    return index[(index["split"] == "val") | index["ocr_test"].astype(bool)]


def summarise(index: pd.DataFrame, checks: Mapping[str, Check]) -> dict:
    """Counts only, plus how many checked plates now also occur in another split."""
    wanted = rows_to_check(index)
    done = [(row, checks[row.md5]) for row in wanted.itertuples() if row.md5 in checks]
    split_of_text: dict[str, set[str]] = {}
    for row in index.itertuples():
        check = checks.get(row.md5)
        text = check.text if check else row.text
        if isinstance(text, str) and text:
            split_of_text.setdefault(text, set()).add(row.split)
    verdicts = pd.Series([c.verdict for _, c in done], dtype=str).value_counts()
    return {
        "to_check": len(wanted),
        "checked": len(done),
        "verdicts": {str(k): int(v) for k, v in verdicts.items()},
        "checked_images_whose_plate_is_in_another_split": sum(
            len(split_of_text.get(c.text, set())) > 1 for _, c in done
        ),
    }


def corrected_labels(index: pd.DataFrame, checks: Mapping[str, Check]) -> pd.DataFrame:
    """Hand-checked plate text for every row that had to be checked.

    Unreadable plates and bad boxes get no text, so they are left out of OCR
    scoring. Split membership and detection boxes are not touched. Raises if a row
    has not been checked.
    """
    wanted = rows_to_check(index)
    missing = sum(md5 not in checks for md5 in wanted["md5"])
    if missing:
        raise ValueError(f"{missing} labels are not checked yet")
    texts = [checks[md5].text for md5 in wanted["md5"]]
    return pd.DataFrame(
        {
            "md5": wanted["md5"].to_list(),
            "part": ["ocr_test" if t else "val" for t in wanted["ocr_test"].astype(bool)],
            "verdict": [checks[md5].verdict for md5 in wanted["md5"]],
            "text": texts,
            "text_valid": [is_indian_format(t) for t in texts],
        }
    )
