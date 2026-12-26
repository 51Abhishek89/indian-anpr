"""Exact and perceptual image hashes."""

import hashlib
from pathlib import Path

import cv2
import numpy as np


def md5_file(path: Path) -> str:
    """Content hash. Also used as a stable image id that carries no plate text."""
    return hashlib.md5(path.read_bytes()).hexdigest()


def phash(gray: np.ndarray) -> int:
    """64-bit DCT perceptual hash of a grayscale image.

    Resize to 32x32, take the 8x8 lowest-frequency DCT coefficients, and set one
    bit per coefficient that is above their median.
    """
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    low = cv2.dct(small)[:8, :8].flatten()
    bits = low > np.median(low)
    return int.from_bytes(np.packbits(bits).tobytes(), "big")


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()
