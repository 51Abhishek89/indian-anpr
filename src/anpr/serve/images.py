"""Checks on an uploaded image. Everything happens in memory."""

import io
import warnings

import numpy as np
from PIL import Image, ImageOps

FORMATS = ("JPEG", "PNG", "WEBP")


class BadImage(ValueError):
    """An upload that is refused. `status` is the HTTP status code to use."""

    def __init__(self, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.status = status


def decode(data: bytes, limits: dict) -> np.ndarray:
    """Upright RGB array, or BadImage."""
    if not data:
        raise BadImage("The file is empty.")
    if len(data) > limits["max_bytes"]:
        raise BadImage(f"File is larger than {limits['max_bytes'] // 2**20} MB.", 413)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            image = Image.open(io.BytesIO(data), formats=FORMATS)
            width, height = image.size  # from the header, before decoding pixels
            if width * height > limits["max_pixels"]:
                raise BadImage("Image has too many pixels.", 413)
            if min(width, height) < limits["min_side"]:
                raise BadImage("Image is too small.")
            return np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
    except BadImage:
        raise
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as error:
        raise BadImage("Image has too many pixels.", 413) from error
    except Exception as error:
        raise BadImage("Not a readable JPEG, PNG or WebP image.", 415) from error
