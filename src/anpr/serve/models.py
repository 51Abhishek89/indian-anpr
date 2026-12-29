"""The detectors and the OCR reader, on CPU."""

from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from anpr.config import REPO_ROOT, load_config
from anpr.metrics import nms
from anpr.ocr.ctc import CHARSET
from anpr.ocr.preprocess import to_input

Detections = tuple[np.ndarray, np.ndarray]  # boxes (N, 4) in pixels, scores (N,)


def session(path: Path) -> ort.InferenceSession:
    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


def letterbox(rgb: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray, tuple[int, int]]:
    """Resize keeping the aspect ratio and pad to size x size, as in training.

    Also returns the (x, y, x, y) factors actually applied, which differ slightly
    from each other because the new size is a whole number of pixels.
    """
    height, width = rgb.shape[:2]
    scale = min(size / height, size / width)
    new_width, new_height = round(width * scale), round(height * scale)
    left, top = (size - new_width) // 2, (size - new_height) // 2
    canvas = np.full((size, size, 3), 114, np.uint8)
    canvas[top : top + new_height, left : left + new_width] = cv2.resize(
        rgb, (new_width, new_height), interpolation=cv2.INTER_LINEAR
    )
    factors = np.array([new_width / width, new_height / height] * 2)
    return canvas, factors, (left, top)


def decode_yolo(
    output: np.ndarray,
    scale: np.ndarray | float,
    pad: tuple[int, int],
    shape: tuple,
    confidence: float,
    nms_iou: float,
) -> Detections:
    """Boxes of one image's model output, mapped back to the original image.

    Ultralytics exports either final rows (N, 6) of (x1, y1, x2, y2, score, class)
    or raw candidates (4 + classes, N) of (cx, cy, w, h, class scores...), depending
    on which head the model predicts with.
    """
    if output.shape[1] == 6:
        rows = output[output[:, 4] >= confidence]
    else:
        centre, size = output[:2].T, output[2:4].T
        score = output[4:].max(axis=0)
        rows = np.column_stack([centre - size / 2, centre + size / 2, score])
        rows = rows[score >= confidence]
    boxes = (rows[:, :4] - np.array([*pad, *pad])) / scale
    boxes = np.clip(boxes, 0, [shape[1], shape[0], shape[1], shape[0]])
    scores = rows[:, 4]
    keep = nms(boxes, scores, nms_iou)
    return boxes[keep], scores[keep]


class YoloDetector:
    def __init__(self, path: Path, settings: dict) -> None:
        self.session = session(path)
        self.input = self.session.get_inputs()[0]
        self.size = int(self.input.shape[2])
        self.settings = settings

    def __call__(self, rgb: np.ndarray) -> Detections:
        canvas, scale, pad = letterbox(rgb, self.size)
        blob = canvas.transpose(2, 0, 1)[None].astype(np.float32) / 255
        output = self.session.run(None, {self.input.name: blob})[0][0]
        return decode_yolo(
            output, scale, pad, rgb.shape, self.settings["confidence"], self.settings["nms_iou"]
        )


class Classical:
    """The Phase 1 contour + HOG + SVM detector with its val-chosen settings."""

    def __init__(self, path: Path) -> None:
        import json

        import joblib

        from anpr.detection.classical import ClassicalDetector
        from anpr.detection.fast_svm import faster
        from anpr.detection.localise import Limits, Params

        def read(name: str) -> dict:
            return json.loads((REPO_ROOT / "results" / name).read_text(encoding="utf-8"))

        config = load_config("configs/classical.yaml")
        localiser = read("classical_localiser.json")
        limits = localiser["limits"]
        self.detector = ClassicalDetector(
            Limits(tuple(limits["aspect"]), tuple(limits["area"]), limits["min_height"]),
            Params(**localiser["chosen"]),
            config["work_max_side"],
            config["max_candidates"],
            tuple(config["hog"]["window"]),
            svm=faster(joblib.load(path)),  # our own file, never an uploaded one
            **read("classical_thresholds.json")["with_svm"],
        )

    def __call__(self, rgb: np.ndarray) -> Detections:
        boxes, scores = self.detector.detect(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
        order = np.argsort(-scores)
        return boxes[order], scores[order]


def ctc_read(logits: np.ndarray) -> tuple[str, float]:
    """Greedy text of (T, classes) logits and its confidence: the product over the
    characters of the highest probability each one reached."""
    shifted = np.exp(logits - logits.max(axis=1, keepdims=True))
    probabilities = shifted / shifted.sum(axis=1, keepdims=True)
    characters: list[str] = []
    peaks: list[float] = []
    previous = 0
    for label, row in zip(probabilities.argmax(axis=1), probabilities, strict=True):
        if label and label != previous:
            characters.append(CHARSET[label - 1])
            peaks.append(float(row[label]))
        elif label:
            peaks[-1] = max(peaks[-1], float(row[label]))
        previous = label
    return "".join(characters), float(np.prod(peaks)) if peaks else 0.0


class CrnnReader:
    def __init__(self, path: Path, height: int, width: int) -> None:
        self.session = session(path)
        self.name = self.session.get_inputs()[0].name
        self.height, self.width = height, width

    def __call__(self, gray: np.ndarray) -> tuple[str, float]:
        blob = to_input(gray, self.height, self.width)[None, None]
        return ctc_read(self.session.run(None, {self.name: blob})[0][:, 0])
