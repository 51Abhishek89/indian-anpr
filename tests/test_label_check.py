from pathlib import Path

import pandas as pd
import pytest

from anpr.data.label_check import (
    Check,
    corrected_labels,
    judge,
    load_checks,
    rows_to_check,
    save_checks,
    summarise,
)


def test_judge() -> None:
    assert judge("XX09YZ0000", "xx 09 yz 0000") == Check("ok", "XX09YZ0000")
    assert judge("XX09YZ0000", "XX09YZ0001") == Check("corrected", "XX09YZ0001")
    assert judge("XX09YZ0000", "whatever", "unreadable") == Check("unreadable", "")
    with pytest.raises(ValueError):
        judge("XX09YZ0000", "  ")


def test_save_and_load_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "sub" / "checks.csv"
    assert load_checks(path) == {}
    checks = {"001": Check("ok", "0123"), "002": Check("unreadable", "")}
    save_checks(path, checks)
    assert load_checks(path) == checks


def test_summary_flags_corrections_that_cross_splits() -> None:
    index = pd.DataFrame(
        {
            "md5": ["a", "b", "c"],
            "split": ["val", "test", "test"],
            "ocr_test": [False, True, False],
            "text": ["XX09YZ0000", "XX09YZ0001", "XX09YZ0002"],
        }
    )
    assert list(rows_to_check(index).md5) == ["a", "b"]
    summary = summarise(index, {"b": Check("corrected", "XX09YZ0000")})
    assert (summary["to_check"], summary["checked"]) == (2, 1)
    assert summary["verdicts"] == {"corrected": 1}
    assert summary["checked_images_whose_plate_is_in_another_split"] == 1


def test_corrected_labels_need_every_row_and_drop_unreadable_text() -> None:
    index = pd.DataFrame(
        {"md5": ["a", "b", "c"], "split": ["val", "test", "test"], "ocr_test": [False, True, False]}
    )
    checks = {"a": Check("unreadable", ""), "b": Check("corrected", "XX09YZ1234")}
    result = corrected_labels(index, checks)
    assert result["md5"].to_list() == ["a", "b"]
    assert result["part"].to_list() == ["val", "ocr_test"]
    assert result["text"].to_list() == ["", "XX09YZ1234"]
    assert result["text_valid"].to_list() == [False, True]
    with pytest.raises(ValueError):
        corrected_labels(index, {"a": checks["a"]})
