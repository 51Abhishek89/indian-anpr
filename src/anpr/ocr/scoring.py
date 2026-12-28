"""Character error rate, exact match and character confusions."""

from collections import Counter
from collections.abc import Sequence

import numpy as np


def align(truth: str, predicted: str) -> list[tuple[str, str]]:
    """Minimum edit alignment as (true, predicted) pairs; "-" marks a gap."""
    rows, columns = len(truth) + 1, len(predicted) + 1
    cost = np.zeros((rows, columns), dtype=int)
    cost[:, 0], cost[0, :] = np.arange(rows), np.arange(columns)
    for i in range(1, rows):
        for j in range(1, columns):
            change = cost[i - 1, j - 1] + (truth[i - 1] != predicted[j - 1])
            cost[i, j] = min(change, cost[i - 1, j] + 1, cost[i, j - 1] + 1)
    pairs, i, j = [], len(truth), len(predicted)
    while i or j:
        if i and j and cost[i, j] == cost[i - 1, j - 1] + (truth[i - 1] != predicted[j - 1]):
            pairs.append((truth[i - 1], predicted[j - 1]))
            i, j = i - 1, j - 1
        elif i and cost[i, j] == cost[i - 1, j] + 1:
            pairs.append((truth[i - 1], "-"))
            i -= 1
        else:
            pairs.append(("-", predicted[j - 1]))
            j -= 1
    return pairs[::-1]


def edit_distance(truth: str, predicted: str) -> int:
    return sum(a != b for a, b in align(truth, predicted))


def confusions(truths: Sequence[str], predictions: Sequence[str], top: int = 30) -> list[list]:
    """The most frequent character errors as [true, predicted, count]."""
    counts = Counter(
        pair
        for t, p in zip(truths, predictions, strict=True)
        for pair in align(t, p)
        if pair[0] != pair[1]
    )
    return [[a, b, n] for (a, b), n in counts.most_common(top)]


def score(
    truths: Sequence[str],
    predictions: Sequence[str],
    groups: Sequence,
    samples: int = 2000,
    confidence: float = 0.95,
    seed: int = 0,
) -> dict[str, dict[str, float]]:
    """CER and exact match, with intervals from resampling whole groups."""
    table = np.array(
        [
            [edit_distance(t, p), len(t), t == p, 1]
            for t, p in zip(truths, predictions, strict=True)
        ],
        dtype=float,
    )
    _, inverse = np.unique(np.asarray(groups), return_inverse=True)
    totals = np.zeros((inverse.max() + 1, 4))
    np.add.at(totals, inverse, table)
    rng = np.random.default_rng(seed)
    drawn = totals[rng.integers(0, len(totals), (samples, len(totals)))].sum(axis=1)
    point = totals.sum(axis=0)
    tail = 100 * (1 - confidence) / 2
    result = {}
    for name, top, bottom in [("cer", 0, 1), ("exact_match", 2, 3)]:
        values = drawn[:, top] / drawn[:, bottom]
        result[name] = {
            "value": float(point[top] / point[bottom]),
            "low": float(np.percentile(values, tail)),
            "high": float(np.percentile(values, 100 - tail)),
        }
    return result
