"""Character set and greedy CTC decoding. Class 0 is the CTC blank."""

from collections.abc import Sequence

CHARSET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
CLASSES = len(CHARSET) + 1


def encode(text: str) -> list[int]:
    return [CHARSET.index(char) + 1 for char in text]


def greedy_decode(best: Sequence[int]) -> str:
    """Collapse repeats, then drop blanks. A blank between two equal classes
    keeps both, which is how "11" survives."""
    out, previous = [], 0
    for label in best:
        if label != previous and label != 0:
            out.append(CHARSET[label - 1])
        previous = label
    return "".join(out)
