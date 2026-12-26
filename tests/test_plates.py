"""All plates here are made up: XX is not an Indian state code."""

import pytest

from anpr.plates import is_indian_format, normalise_plate


def test_normalise_strips_separators() -> None:
    assert normalise_plate("xx.09 yz-0000") == "XX09YZ0000"


@pytest.mark.parametrize("text", ["XX09YZ0000", "XX9YZ0000", "XX090000", "00BH0000XX"])
def test_valid_formats(text: str) -> None:
    assert is_indian_format(text)


@pytest.mark.parametrize("text", ["", "MODELNAME", "XX09YZ00", "XX0900000", "X009YZ0000"])
def test_invalid_formats(text: str) -> None:
    assert not is_indian_format(text)
