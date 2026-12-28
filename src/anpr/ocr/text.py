"""Random Indian registration numbers, and format-aware correction of OCR output."""

import random
from collections.abc import Collection

from anpr.plates import is_indian_format, normalise_plate

STATES = (  # noqa: SIM905
    "AN AP AR AS BR CG CH DD DL GA GJ HP HR JH JK KA KL LA LD MH ML MN MP MZ NL OD PB PY "
    "RJ SK TN TR TS UK UP WB"
).split()  # noqa: SIM905
SERIES_LETTERS = "ABCDEFGHJKLMNPQRSTUVWXYZ"  # I and O are not issued in series

_TO_DIGIT = {
    "O": "0",
    "Q": "0",
    "D": "0",
    "I": "1",
    "L": "1",
    "Z": "2",
    "A": "4",
    "S": "5",
    "G": "6",
    "T": "7",
    "B": "8",
}
_TO_LETTER = {"0": "D", "1": "L", "2": "Z", "4": "A", "5": "S", "6": "G", "7": "T", "8": "B"}


def random_parts(rng: random.Random, bharat_share: float = 0.08) -> list[str]:
    """Parts of one registration, for example ["MH", "12", "AB", "1234"]."""
    number = f"{rng.randrange(1, 10000):04d}"
    if rng.random() < bharat_share:
        series = "".join(rng.choices(SERIES_LETTERS, k=rng.choice([1, 2, 2])))
        return [f"{rng.randrange(21, 31)}", "BH", number, series]
    state = rng.choice(STATES)
    if state == "DL" and rng.random() < 0.5:
        district = str(rng.randrange(1, 10))
    else:
        district = f"{rng.randrange(1, 100):02d}"
    length = rng.choices([0, 1, 2, 3], weights=[3, 30, 62, 5])[0]
    series = "".join(rng.choices(SERIES_LETTERS, k=length))
    return [part for part in (state, district, series, number) if part]


def sample_parts(
    seed: int, index: int, forbidden: Collection[str], bharat_share: float = 0.08
) -> list[str]:
    """The plate of sample `index`. It depends only on the arguments, so the whole
    training stream can be regenerated elsewhere and checked for leaks."""
    rng = random.Random(f"{seed}:{index}")
    while True:
        parts = random_parts(rng, bharat_share)
        if "".join(parts) not in forbidden:
            return parts


def _templates(length: int) -> list[str]:
    """L = letter, D = digit, B and H literal. s and S mark state positions."""
    found = [
        "SS" + "D" * d + "L" * k + "DDDD"
        for d in (2, 1)
        for k in (2, 1, 3, 0)
        if 2 + d + k + 4 == length
    ]
    found += ["DDBHDDDD" + "L" * k for k in (2, 1) if 8 + k == length]
    return found


def _fit(text: str, template: str) -> tuple[str, int] | None:
    """`text` forced into `template` using look-alike swaps only, with the swap count."""
    out, swaps = [], 0
    for char, kind in zip(text, template, strict=True):
        if kind == "D":
            new = char if char.isdigit() else _TO_DIGIT.get(char)
        elif kind in "BH":
            new = kind if char == kind or (kind == "B" and char == "8") else None
        else:
            new = char if char.isalpha() else ("O" if kind == "S" and char == "0" else None)
            new = new or _TO_LETTER.get(char)
        if new is None:
            return None
        out.append(new)
        swaps += new != char
    return "".join(out), swaps


def correct_format(text: str) -> str:
    """Fix look-alike characters that break the Indian format. Text that already
    fits, or cannot be made to fit, is returned unchanged."""
    text = normalise_plate(text)
    if is_indian_format(text) and (text[:2] in STATES or text[2:4] == "BH"):
        return text
    options = []
    for order, template in enumerate(_templates(len(text))):
        fitted = _fit(text, template)
        if fitted:
            value, swaps = fitted
            unknown = template.startswith("SS") and value[:2] not in STATES
            options.append((unknown, swaps, order, value))
    if not options:
        return text
    unknown, _, _, value = min(options)
    return text if unknown and is_indian_format(text) else value
