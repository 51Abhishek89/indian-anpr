"""HOG features and the full classical detector."""

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from anpr.detection.localise import Limits, Params, candidates, shrink
from anpr.metrics import nms


def make_hog(window: tuple[int, int]) -> cv2.HOGDescriptor:
    return cv2.HOGDescriptor(window, (16, 16), (8, 8), (8, 8), 9)


def hog_features(gray: np.ndarray, boxes: np.ndarray, hog: cv2.HOGDescriptor) -> np.ndarray:
    """One HOG vector per box, after resizing each crop to the HOG window."""
    window = tuple(hog.winSize)
    result = np.zeros((len(boxes), hog.getDescriptorSize()), dtype=np.float32)
    height, width = gray.shape
    for i, box in enumerate(boxes):
        x1, y1 = max(int(box[0]), 0), max(int(box[1]), 0)
        x2, y2 = min(int(round(box[2])), width), min(int(round(box[3])), height)
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        crop = cv2.resize(gray[y1:y2, x1:x2], window, interpolation=cv2.INTER_LINEAR)
        result[i] = hog.compute(crop).reshape(-1)
    return result


@dataclass
class ClassicalDetector:
    """Contour candidates, then either the SVM verifier or edge density."""

    limits: Limits
    params: Params
    max_side: int
    max_candidates: int
    hog_window: tuple[int, int]
    svm: Any = None  # fitted scikit-learn pipeline with decision_function
    score_threshold: float = 0.0
    nms_iou: float = 0.3
    top_k: int | None = None  # used when there is no SVM

    def propose(self, gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """All candidates with their scores, in original image coordinates."""
        small, scale = shrink(gray, self.max_side)
        boxes, density = candidates(small, self.limits, self.params, self.max_candidates)
        if self.svm is None or len(boxes) == 0:
            return boxes * scale, density
        features = hog_features(small, boxes, make_hog(self.hog_window))
        return boxes * scale, self.svm.decision_function(features)

    def select(self, boxes: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Apply the threshold (or top-k) and non-maximum suppression."""
        if self.svm is not None:
            keep = scores >= self.score_threshold
            boxes, scores = boxes[keep], scores[keep]
        kept = nms(boxes, scores, self.nms_iou)
        if self.svm is None:
            kept = kept[: self.top_k]
        return boxes[kept], scores[kept]

    def detect(self, gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.select(*self.propose(gray))
