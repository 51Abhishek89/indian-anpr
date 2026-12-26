"""Optional perspective correction of a plate crop."""

import cv2
import numpy as np


def order_corners(points: np.ndarray) -> np.ndarray:
    """Order four points as top-left, top-right, bottom-right, bottom-left."""
    total = points.sum(axis=1)
    difference = points[:, 0] - points[:, 1]
    index = [total.argmin(), difference.argmax(), total.argmax(), difference.argmin()]
    return points[index].astype(np.float32)


def find_quad(gray: np.ndarray, min_share: float = 0.4) -> np.ndarray | None:
    """Largest four-cornered outline covering at least `min_share` of the crop."""
    edges = cv2.Canny(cv2.bilateralFilter(gray, 7, 50, 50), 50, 150)
    edges = cv2.dilate(edges, None, iterations=1)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        if cv2.contourArea(contour) < min_share * gray.size:
            break
        polygon = cv2.approxPolyDP(contour, 0.02 * cv2.arcLength(contour, True), True)
        if len(polygon) == 4 and cv2.isContourConvex(polygon):
            return order_corners(polygon.reshape(4, 2).astype(float))
    return None


def warp(image: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """Map the quadrilateral `corners` to an upright rectangle."""
    top_left, top_right, bottom_right, bottom_left = corners
    width = int(
        max(np.linalg.norm(top_right - top_left), np.linalg.norm(bottom_right - bottom_left))
    )
    height = int(
        max(np.linalg.norm(bottom_left - top_left), np.linalg.norm(bottom_right - top_right))
    )
    width, height = max(width, 1), max(height, 1)
    target = np.array(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype=np.float32
    )
    return cv2.warpPerspective(image, cv2.getPerspectiveTransform(corners, target), (width, height))
