from pathlib import Path

import pandas as pd
import pytest

from anpr.data.label_check import Check, judge, load_checks, save_checks, summarise


def test_judge() -> None:
    assert judge("MH02AB1234", "mh 02 ab 1234") == Check("ok", "MH02AB1234")
    assert judge("MH02AB1234", "MH02AB1235") == Check("corrected", "MH02AB1235")
    assert judge("MH02AB1234", "whatever", "unreadable") == Check("unreadable", "")
    with pytest.raises(ValueError):
        judge("MH02AB1234", "  ")


def test_save_and_load_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "sub" / "checks.csv"
    assert load_checks(path) == {}
    checks = {"001": Check("ok", "0123"), "002": Check("unreadable", "")}
    save_checks(path, checks)
    assert load_checks(path) == checks


def test_summary_flags_corrections_that_cross_splits() -> None:
    index = pd.DataFrame(
        {"md5": ["a", "b"], "split": ["train", "test"], "text": ["MH02AB1234", "MH02AB1235"]}
    )
    summary = summarise(index, {"b": Check("corrected", "MH02AB1234")}, ["test"])
    assert summary["checked"] == 1
    assert summary["verdicts"] == {"corrected": 1}
    assert summary["checked_images_whose_plate_is_in_another_split"] == 1
