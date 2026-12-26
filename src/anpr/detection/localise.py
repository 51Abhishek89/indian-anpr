"""Find plate-like regions with classical image processing."""

from dataclasses import dataclass

import cv2
import numpy as np

from anpr.metrics import nms

METHODS = ("canny", "adaptive", "morph")


@dataclass(frozen=True)
class Limits:
    """Shape limits for a candidate, learnt from training boxes."""

    aspect: tuple[float, float]  # width / height
    area: tuple[float, float]  # share of the image area
    min_height: int = 8  # pixels in the working image


@dataclass(frozen=True)
class Params:
    method: str = "all"  # one of METHODS, or "all"
    bilateral: bool = True
    close_width: int = 17


def limits_from_boxes(
    boxes: np.ndarray, image_areas: np.ndarray, quantiles: tuple[float, float]
) -> Limits:
    width, height = boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]
    valid = (width > 0) & (height > 0)
    aspect = np.quantile(width[valid] / height[valid], quantiles)
    area = np.quantile((width * height)[valid] / image_areas[valid], quantiles)
    return Limits((float(aspect[0]), float(aspect[1])), (float(area[0]), float(area[1])))


def shrink(gray: np.ndarray, max_side: int) -> tuple[np.ndarray, float]:
    """Return the working image and the factor that maps it back to the original."""
    scale = min(1.0, max_side / max(gray.shape))
    if scale == 1.0:
        return gray, 1.0
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return small, 1.0 / scale


def _masks(gray: np.ndarray, method: str, close_width: int) -> list[np.ndarray]:
    """Binary images whose connected shapes may be plates."""
    close = cv2.getStructuringElement(cv2.MORPH_RECT, (close_width, 3))
    if method == "canny":
        edges = cv2.Canny(gray, 50, 150)
        # The raw edges catch the plate border; the closed ones join characters.
        return [edges, cv2.morphologyEx(edges, cv2.MORPH_CLOSE, close)]
    if method == "adaptive":
        binary = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, -5
        )
        return [binary, cv2.morphologyEx(binary, cv2.MORPH_CLOSE, close)]
    if method == "morph":
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (17, 5))
        masks = []
        # Blackhat finds dark characters on light plates, tophat the reverse.
        for operation in (cv2.MORPH_BLACKHAT, cv2.MORPH_TOPHAT):
            strokes = cv2.morphologyEx(gray, operation, kernel)
            gradient = np.abs(cv2.Sobel(strokes, cv2.CV_32F, 1, 0))
            gradient = cv2.normalize(gradient, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            gradient = cv2.GaussianBlur(gradient, (5, 5), 0)
            gradient = cv2.morphologyEx(gradient, cv2.MORPH_CLOSE, close)
            _, binary = cv2.threshold(gradient, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            binary = cv2.erode(binary, None, iterations=1)
            masks.append(cv2.dilate(binary, None, iterations=1))
        return masks
    raise ValueError(f"unknown method: {method}")


def edge_density(gray: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Mean vertical-edge strength in each box. Characters give a high value."""
    integral = cv2.integral(np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0)) / (4 * 255))
    x1, y1, x2, y2 = boxes.astype(int).T
    total = integral[y2, x2] - integral[y1, x2] - integral[y2, x1] + integral[y1, x1]
    return total / np.maximum((x2 - x1) * (y2 - y1), 1)


def candidates(
    gray: np.ndarray, limits: Limits, params: Params, max_candidates: int = 300
) -> tuple[np.ndarray, np.ndarray]:
    """Candidate boxes (N, 4) in `gray` coordinates and their edge-density scores."""
    filtered = cv2.bilateralFilter(gray, 7, 50, 50) if params.bilateral else gray
    methods = METHODS if params.method == "all" else (params.method,)
    height, width = gray.shape
    found = []
    for method in methods:
        for mask in _masks(filtered, method, params.close_width):
            contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
            for contour in contours:
                x, y, w, h = cv2.boundingRect(contour)
                if h < limits.min_height:
                    continue
                if not limits.aspect[0] <= w / h <= limits.aspect[1]:
                    continue
                if not limits.area[0] <= w * h / (width * height) <= limits.area[1]:
                    continue
                found.append((x, y, x + w, y + h))
    if not found:
        return np.zeros((0, 4)), np.zeros(0)
    boxes = np.unique(np.array(found, dtype=float), axis=0)
    scores = edge_density(gray, boxes)
    order = np.argsort(-scores, kind="stable")[: max_candidates * 3]
    keep = nms(boxes[order], scores[order], 0.8)[:max_candidates]
    return boxes[order][keep], scores[order][keep]
