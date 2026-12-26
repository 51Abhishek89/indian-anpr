"""Plate text normalisation and Indian registration format checks."""

import re

# Standard: state (2 letters), RTO (1-2 digits), series (0-3 letters), number (4 digits).
_STANDARD = re.compile(r"^[A-Z]{2}\d{1,2}[A-Z]{0,3}\d{4}$")
# Bharat series: year (2 digits), "BH", number (4 digits), 1-2 letters.
_BHARAT = re.compile(r"^\d{2}BH\d{4}[A-Z]{1,2}$")


def normalise_plate(text: str) -> str:
    """Upper-case and drop everything except A-Z and 0-9."""
    return re.sub(r"[^A-Z0-9]", "", text.upper())


def is_indian_format(text: str) -> bool:
    """True if the normalised text matches a standard or Bharat series plate."""
    cleaned = normalise_plate(text)
    return bool(_STANDARD.match(cleaned) or _BHARAT.match(cleaned))
