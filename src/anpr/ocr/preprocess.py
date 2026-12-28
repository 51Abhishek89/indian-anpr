"""Turn a plate crop into the image an OCR engine reads."""

import cv2
import numpy as np

from anpr.detection.rectify import find_quad, warp


def split_two_line(gray: np.ndarray, max_aspect: float) -> np.ndarray:
    """If the crop is narrower than `max_aspect`, cut it at the emptiest row near
    the middle and put the two lines side by side."""
    height, width = gray.shape
    if height < 8 or width / height >= max_aspect:
        return gray
    ink = np.abs(np.diff(gray.astype(np.int16), axis=1)).sum(axis=1).astype(float)
    ink = np.convolve(ink, np.ones(3) / 3, mode="same")
    low, high = int(0.35 * height), int(0.65 * height) + 1
    # Among equally empty rows prefer the one closest to the middle.
    distance = np.abs(np.arange(low, high) - height / 2)
    cut = low + int(np.lexsort((distance, ink[low:high]))[0])
    top, bottom = gray[:cut], gray[cut:]
    target = max(top.shape[0], bottom.shape[0])
    halves = [
        cv2.resize(half, (max(round(width * target / half.shape[0]), 1), target))
        for half in (top, bottom)
    ]
    return np.hstack(halves)


def prepare(rgb: np.ndarray, settings: dict) -> np.ndarray:
    """Grayscale crop after the optional steps named in `settings`."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    if settings.get("rectify"):
        corners = find_quad(gray)
        if corners is not None:
            gray = warp(gray, corners)
    enhance = settings.get("enhance", "none")
    if enhance == "clahe":
        gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(gray)
    gray = split_two_line(gray, settings.get("two_line_aspect", 0.0))
    if enhance == "otsu":
        gray = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    return gray


def to_input(gray: np.ndarray, height: int, width: int) -> np.ndarray:
    """Fixed-size float image in [-1, 1]: keep the aspect ratio, pad on the right."""
    wanted = min(max(round(gray.shape[1] * height / gray.shape[0]), 1), width)
    resized = cv2.resize(gray, (wanted, height), interpolation=cv2.INTER_LINEAR)
    padded = cv2.copyMakeBorder(resized, 0, 0, 0, width - wanted, cv2.BORDER_REPLICATE)
    return padded.astype(np.float32) / 127.5 - 1.0
