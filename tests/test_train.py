from pathlib import Path

import numpy as np

from anpr.metrics import average_precision, match_flags
from anpr.train.plan import estimate_hours, next_action, select
from anpr.train.yolo_data import yolo_lines


def test_next_action(tmp_path: Path) -> None:
    assert next_action(tmp_path, 60, None) == "train"
    assert next_action(tmp_path, 60, 10) == "resume"
    assert next_action(tmp_path, 60, 59) == "evaluate"
    assert next_action(tmp_path, 60, -1) == "evaluate"
    (tmp_path / "trained.json").write_text("{}")
    assert next_action(tmp_path, 60, 10) == "evaluate"
    (tmp_path / "metrics.json").write_text("{}")
    assert next_action(tmp_path, 60, 10) == "skip"


def test_estimate_hours_scales_training_but_not_validation() -> None:
    assert estimate_hours(train_s=20, total_s=30, fraction=0.2, epochs=36) == 1.1


def test_select_prefers_the_cheaper_run_within_the_margin() -> None:
    assert select([("n", 0.60), ("s", 0.605)], 0.01) == "n"
    assert select([("n", 0.60), ("s", 0.62), ("big", 0.625)], 0.01) == "s"


def test_yolo_lines_clip_and_drop_empty_boxes() -> None:
    lines = yolo_lines([[-10, 0, 50, 20], [5, 5, 5, 9]], 100, 40)
    assert lines == ["0 0.250000 0.250000 0.500000 0.500000"]


def test_match_flags_allow_one_detection_per_plate() -> None:
    truth = np.array([[0, 0, 10, 10]])
    flags = match_flags(truth, np.array([[0, 0, 10, 10], [0, 0, 10, 10]]), np.array([0.5, 0.9]))
    assert not flags[0].any() and flags[1].all()


def test_average_precision_known_values() -> None:
    truth = [np.array([[0, 0, 10, 10]]), np.array([[0, 0, 10, 10]])]
    perfect = [(truth[0], np.array([0.9])), (truth[1], np.array([0.8]))]
    result = average_precision(truth, perfect, [0, 1], samples=50)
    assert result["map50"]["value"] == result["map50_95"]["value"] == 1.0
    # One plate found, the other never: precision 1 up to recall 0.5.
    half = [(truth[0], np.array([0.9])), (np.empty((0, 4)), np.empty(0))]
    value = average_precision(truth, half, [0, 1], samples=50)["map50"]["value"]
    assert abs(value - 51 / 101) < 1e-9
