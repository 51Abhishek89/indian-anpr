import numpy as np
import pytest

from anpr.metrics import group_bootstrap, iou_matrix, match_counts, nms


def test_iou() -> None:
    result = iou_matrix([[0, 0, 10, 10]], [[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]])
    assert result[0] == pytest.approx([1.0, 1 / 3, 0.0])


def test_iou_with_no_boxes() -> None:
    assert iou_matrix(np.zeros((0, 4)), [[0, 0, 1, 1]]).shape == (0, 1)


def test_nms_keeps_best_of_overlapping() -> None:
    boxes = np.array([[0, 0, 10, 10], [1, 0, 11, 10], [50, 50, 60, 60]])
    assert nms(boxes, np.array([0.5, 0.9, 0.1]), 0.5) == [1, 2]


def test_match_counts_allows_one_prediction_per_truth() -> None:
    truth = np.array([[0, 0, 10, 10], [100, 100, 110, 110]])
    predicted = np.array([[0, 0, 10, 10], [0, 0, 10, 9]])
    assert match_counts(truth, predicted, np.array([0.9, 0.8]), 0.5) == (1, 1, 1)
    assert match_counts(truth, np.zeros((0, 4)), np.zeros(0), 0.5) == (0, 0, 2)


def test_group_bootstrap_is_wider_than_image_bootstrap_for_correlated_images() -> None:
    # 10 groups of 20 identical frames: half the groups are always right.
    hits = np.repeat([1, 0] * 5, 20)
    counts = np.column_stack([hits, 1 - hits, 1 - hits, hits])
    grouped = group_bootstrap(counts, np.repeat(np.arange(10), 20), seed=1)["recall"]
    single = group_bootstrap(counts, np.arange(200), seed=1)["recall"]
    assert grouped["value"] == single["value"] == 0.5
    assert grouped["high"] - grouped["low"] > 2 * (single["high"] - single["low"])
