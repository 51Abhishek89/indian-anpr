"""Detection metrics and group-resampled confidence intervals.

Boxes are (xmin, ymin, xmax, ymax) arrays.
"""

from collections.abc import Sequence

import numpy as np

COUNT_COLUMNS = ["tp", "fp", "fn", "hit"]


def iou_matrix(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """IoU of every box in `first` (N, 4) with every box in `second` (M, 4)."""
    first = np.asarray(first, dtype=float).reshape(-1, 4)
    second = np.asarray(second, dtype=float).reshape(-1, 4)
    low = np.maximum(first[:, None, :2], second[None, :, :2])
    high = np.minimum(first[:, None, 2:], second[None, :, 2:])
    inter = np.prod(np.clip(high - low, 0, None), axis=2)
    area_first = np.prod(first[:, 2:] - first[:, :2], axis=1)
    area_second = np.prod(second[:, 2:] - second[:, :2], axis=1)
    union = area_first[:, None] + area_second[None, :] - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def nms(boxes: np.ndarray, scores: np.ndarray, threshold: float) -> list[int]:
    """Greedy non-maximum suppression. Returns kept indices, best score first."""
    order = list(np.argsort(-np.asarray(scores), kind="stable"))
    overlaps = iou_matrix(boxes, boxes)
    keep: list[int] = []
    for i in order:
        if all(overlaps[i, j] <= threshold for j in keep):
            keep.append(int(i))
    return keep


def match_counts(
    truth: np.ndarray, predicted: np.ndarray, scores: np.ndarray, threshold: float
) -> tuple[int, int, int]:
    """(TP, FP, FN) for one image.

    Predictions are taken in score order; each claims the unclaimed truth box it
    overlaps most, if that IoU reaches the threshold.
    """
    overlaps = iou_matrix(predicted, truth)
    claimed: set[int] = set()
    for i in np.argsort(-np.asarray(scores), kind="stable"):
        free = [j for j in range(overlaps.shape[1]) if j not in claimed]
        if not free:
            break
        best = max(free, key=lambda j: overlaps[i, j])
        if overlaps[i, best] >= threshold:
            claimed.add(best)
    matched = len(claimed)
    return matched, overlaps.shape[0] - matched, overlaps.shape[1] - matched


def detection_metrics(counts: np.ndarray) -> dict[str, np.ndarray]:
    """Metrics from per-image counts with columns COUNT_COLUMNS.

    `counts` may be (images, 4), or (samples, 4) already summed per resample
    together with the image count in a fifth column.
    """
    tp, fp, fn, hit, images = np.moveaxis(counts, -1, 0)

    def ratio(top: np.ndarray, bottom: np.ndarray) -> np.ndarray:
        return np.divide(top, bottom, out=np.zeros_like(top, dtype=float), where=bottom > 0)

    return {
        "detection_rate": ratio(hit, images),
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
        "false_positives_per_image": ratio(fp, images),
    }


def group_bootstrap(
    counts: np.ndarray,
    groups: Sequence,
    samples: int = 2000,
    confidence: float = 0.95,
    seed: int = 0,
) -> dict[str, dict[str, float]]:
    """Point estimate and percentile interval, resampling whole groups.

    Images within a group (frames of one video, one burst) are not independent,
    so the group is the unit that is drawn with replacement.
    """
    counts = np.column_stack([counts, np.ones(len(counts))])
    _, inverse = np.unique(np.asarray(groups), return_inverse=True)
    totals = np.zeros((inverse.max() + 1, counts.shape[1]))
    np.add.at(totals, inverse, counts)

    rng = np.random.default_rng(seed)
    drawn = rng.integers(0, len(totals), size=(samples, len(totals)))
    resampled = detection_metrics(totals[drawn].sum(axis=1))
    point = detection_metrics(totals.sum(axis=0))
    tail = 100 * (1 - confidence) / 2
    return {
        name: {
            "value": float(point[name]),
            "low": float(np.percentile(values, tail)),
            "high": float(np.percentile(values, 100 - tail)),
        }
        for name, values in resampled.items()
    }


AP_THRESHOLDS = np.round(np.arange(0.5, 1.0, 0.05), 2)


def match_flags(truth: np.ndarray, boxes: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """(detections, thresholds) booleans: is the detection a true positive?"""
    flags = np.zeros((len(boxes), len(AP_THRESHOLDS)), dtype=bool)
    overlaps = iou_matrix(boxes, truth)
    order = np.argsort(-np.asarray(scores), kind="stable")
    for column, threshold in enumerate(AP_THRESHOLDS):
        free = np.ones(overlaps.shape[1], dtype=bool)
        for i in order:
            if not free.any():
                break
            best = int(np.argmax(np.where(free, overlaps[i], -1.0)))
            if overlaps[i, best] >= threshold:
                flags[i, column], free[best] = True, False
    return flags


def _ap(flags: np.ndarray, weights: np.ndarray, truths: float) -> np.ndarray:
    """101-point interpolated AP per threshold. Rows are sorted by score."""
    if truths == 0 or len(flags) == 0:
        return np.zeros(flags.shape[1])
    hits = np.cumsum(flags * weights[:, None], axis=0)
    seen = np.maximum(np.cumsum(weights), 1e-12)[:, None]
    recall, precision = hits / truths, hits / seen
    envelope = np.maximum.accumulate(precision[::-1], axis=0)[::-1]
    points = np.linspace(0, 1, 101)
    result = np.zeros(flags.shape[1])
    for column in range(flags.shape[1]):
        index = np.searchsorted(recall[:, column], points, side="left")
        reached = index < len(recall)
        result[column] = envelope[index[reached], column].sum() / len(points)
    return result


def average_precision(
    truths: Sequence[np.ndarray],
    detections: Sequence[tuple[np.ndarray, np.ndarray]],
    groups: Sequence,
    samples: int = 2000,
    confidence: float = 0.95,
    seed: int = 0,
) -> dict[str, dict[str, float]]:
    """AP50 and AP50-95 over all images, with group bootstrap intervals.

    `detections` holds (boxes, scores) per image.
    """
    _, inverse = np.unique(np.asarray(groups), return_inverse=True)
    flags = np.vstack([match_flags(t, b, s) for t, (b, s) in zip(truths, detections, strict=True)])
    scores = np.concatenate([np.asarray(s, dtype=float) for _, s in detections])
    owner = np.concatenate(
        [np.full(len(s), g) for g, (_, s) in zip(inverse, detections, strict=True)]
    )
    owner = owner.astype(int)
    order = np.argsort(-scores, kind="stable")
    flags, owner = flags[order], owner[order]
    per_group = np.zeros(inverse.max() + 1)
    np.add.at(per_group, inverse, [len(t) for t in truths])

    rng = np.random.default_rng(seed)
    values = np.zeros((samples, 2))
    for i in range(samples):
        times = np.bincount(
            rng.integers(0, len(per_group), len(per_group)), minlength=len(per_group)
        )
        ap = _ap(flags, times[owner].astype(float), float((times * per_group).sum()))
        values[i] = ap[0], ap.mean()
    ap = _ap(flags, np.ones(len(flags)), float(per_group.sum()))
    tail = 100 * (1 - confidence) / 2
    return {
        name: {
            "value": float(value),
            "low": float(np.percentile(values[:, k], tail)),
            "high": float(np.percentile(values[:, k], 100 - tail)),
        }
        for k, (name, value) in enumerate([("map50", ap[0]), ("map50_95", ap.mean())])
    }
