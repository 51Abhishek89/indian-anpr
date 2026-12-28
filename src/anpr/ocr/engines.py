"""The three readers behind one interface: a prepared grayscale crop in, text out."""

import os
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np

from anpr.ocr.ctc import CHARSET
from anpr.ocr.preprocess import to_input
from anpr.plates import normalise_plate

Reader = Callable[[np.ndarray], str]


def tesseract_path() -> str:
    default = Path("C:/Program Files/Tesseract-OCR/tesseract.exe")
    found = shutil.which("tesseract") or (str(default) if default.exists() else None)
    if not found:
        raise SystemExit("Tesseract is not installed. See docs/PROGRESS.md, Phase 3 steps.")
    return found


def tesseract(options: dict) -> Reader:
    command = [
        tesseract_path(),
        "stdin",
        "stdout",
        "--psm",
        str(options.get("psm", 7)),
        "-c",
        f"tessedit_char_whitelist={CHARSET}",
    ]
    environment = os.environ | {"OMP_THREAD_LIMIT": "1"}

    def read(gray: np.ndarray) -> str:
        if gray.shape[0] < 64:  # Tesseract needs characters of some size
            scale = 64 / gray.shape[0]
            gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        gray = cv2.copyMakeBorder(gray, 10, 10, 10, 10, cv2.BORDER_REPLICATE)
        done = subprocess.run(
            command,
            input=cv2.imencode(".png", gray)[1].tobytes(),
            capture_output=True,
            env=environment,
            check=True,
        )
        return normalise_plate(done.stdout.decode("utf-8", "ignore"))

    return read


def easyocr(options: dict) -> Reader:
    import easyocr as library
    import torch

    torch.set_num_threads(1)
    model = library.Reader(["en"], gpu=False, verbose=False)

    def read(gray: np.ndarray) -> str:
        if options.get("detector"):
            found = model.readtext(gray, allowlist=CHARSET)  # boxes, top to bottom
            found = sorted(found, key=lambda f: (f[0][0][1] // (gray.shape[0] / 2), f[0][0][0]))
            texts = [f[1] for f in found]
        else:
            texts = model.recognize(gray, allowlist=CHARSET, detail=0)
        return normalise_plate("".join(texts))

    return read


def crnn(options: dict, weights: Path, height: int, width: int) -> Reader:
    import torch

    from anpr.ocr import crnn as network

    torch.set_num_threads(1)
    model = network.load(weights)

    def read(gray: np.ndarray) -> str:
        return network.read(model, to_input(gray, height, width)[None])[0]

    return read
