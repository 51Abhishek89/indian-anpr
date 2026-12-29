"""Detect, crop, clean, read, correct."""

import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from anpr.config import REPO_ROOT, load_config
from anpr.ocr.preprocess import prepare
from anpr.ocr.text import correct_format
from anpr.plates import is_indian_format
from anpr.serve import models

Detector = Callable[[np.ndarray], models.Detections]


@dataclass
class Plate:
    box: list[int]
    detector_score: float
    raw_text: str
    text: str
    confidence: float
    sure: bool
    reasons: list[str]
    crop: np.ndarray = field(repr=False)
    cleaned: np.ndarray = field(repr=False)


@dataclass
class Result:
    detector: str
    plates: list[Plate]
    timings_ms: dict[str, float]


@dataclass
class Pipeline:
    detectors: dict[str, Detector]  # "yolo" and/or "classical", preferred first
    reader: Callable[[np.ndarray], tuple[str, float]]
    settings: dict
    placeholders: list[str] = field(default_factory=list)  # what is not final yet

    def __call__(self, rgb: np.ndarray, detector: str | None = None) -> Result:
        name = detector or next(iter(self.detectors))
        ocr = self.settings["ocr"]
        start = time.perf_counter()
        boxes, scores = self.detectors[name](rgb)
        timings = {"detect": _since(start), "clean": 0.0, "read": 0.0}
        plates = []
        for box, score in list(zip(boxes, scores, strict=True))[
            : self.settings["limits"]["max_plates"]
        ]:
            x1, y1 = (max(int(v), 0) for v in box[:2])
            x2, y2 = (int(np.ceil(v)) for v in box[2:])
            crop = rgb[y1:y2, x1:x2]
            if min(crop.shape[:2]) < 4:
                continue
            start = time.perf_counter()
            cleaned = prepare(crop, ocr["preprocess"])
            timings["clean"] += _since(start)
            start = time.perf_counter()
            raw, confidence = self.reader(cleaned)
            text = correct_format(raw) if ocr["format_correction"] else raw
            timings["read"] += _since(start)
            reasons = self._doubts(text, confidence)
            plates.append(
                Plate(
                    [x1, y1, x2, y2],
                    float(score),
                    raw,
                    text,
                    confidence,
                    not reasons,
                    reasons,
                    crop,
                    cleaned,
                )
            )
        timings["total"] = sum(timings.values())
        return Result(name, plates, timings)

    def _doubts(self, text: str, confidence: float) -> list[str]:
        reasons = []
        if "ocr" in self.placeholders:
            reasons.append("placeholder OCR model")
        if confidence < self.settings["ocr"]["not_sure_below"]:
            reasons.append("low confidence")
        if not is_indian_format(text):
            reasons.append("not an Indian number format")
        return reasons


def _since(start: float) -> float:
    return 1000 * (time.perf_counter() - start)


def load_pipeline() -> Pipeline:
    """The models of configs/app.yaml, with stand-ins for missing ones."""
    settings = load_config("configs/app.yaml")
    paths = {name: REPO_ROOT / value for name, value in settings["models"].items()}
    detectors: dict[str, Detector] = {}
    placeholders = []
    if paths["detector"].exists():
        detectors["yolo"] = models.YoloDetector(paths["detector"], settings["detector"])
    else:
        placeholders.append("detector")
    if paths["classical"].exists():
        detectors["classical"] = models.Classical(paths["classical"])
    if not detectors:
        raise RuntimeError("no detector: add weights/detector.onnx or weights/hog_svm.joblib")
    ocr_path = paths["ocr"]
    if not ocr_path.exists():
        ocr_path = paths["ocr_placeholder"]
        placeholders.append("ocr")
    if not ocr_path.exists():
        raise RuntimeError("no OCR model: run scripts/export_onnx.py --placeholder-ocr")
    reader = models.CrnnReader(ocr_path, settings["ocr"]["height"], settings["ocr"]["width"])
    return Pipeline(detectors, reader, settings, placeholders)
