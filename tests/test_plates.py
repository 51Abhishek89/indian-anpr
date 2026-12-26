import pytest

from anpr.plates import is_indian_format, normalise_plate


def test_normalise_strips_separators() -> None:
    assert normalise_plate("mh.02 ab-1234") == "MH02AB1234"


@pytest.mark.parametrize("text", ["MH02AB1234", "DL6CL0457", "HP896786", "22BH1234AA"])
def test_valid_formats(text: str) -> None:
    assert is_indian_format(text)


@pytest.mark.parametrize("text", ["", "TERRANO", "TN21TC31", "MH4705851", "M102AB1234"])
def test_invalid_formats(text: str) -> None:
    assert not is_indian_format(text)
