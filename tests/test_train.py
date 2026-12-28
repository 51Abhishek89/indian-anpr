import json
from pathlib import Path

import numpy as np
import pytest

from anpr.metrics import average_precision, match_flags
from anpr.train import detector
from anpr.train.compare import compare, format_table, load_reference, load_results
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


def test_ablation_with_base_needs_no_grid_results(tmp_path: Path, monkeypatch) -> None:
    calls = []
    monkeypatch.setattr(detector, "run", lambda *args: calls.append(args[:4]))
    monkeypatch.setattr(detector, "report", lambda _: pytest.fail("report needs the grid"))
    detector.ablation(tmp_path, tmp_path, "n640", None)
    assert [c[0] for c in calls] == [
        "n640_control",
        "n640_no_mosaic",
        "n640_no_colour",
        "n640_tilt",
    ]
    assert all(c[1:3] == ("yolo26n.pt", 640) for c in calls)
    assert calls[0][3] == {}
    calls.clear()
    detector.ablation(tmp_path, tmp_path, "n640", "tilt")
    assert calls == [("n640_tilt", "yolo26n.pt", 640, {"degrees": 10.0, "perspective": 0.0005})]


def _result(score: float) -> dict:
    metrics = dict.fromkeys(["map50", "map50_95", "precision", "recall"], score)
    return {"metrics": {"val": metrics, "val_tkm": metrics}, "versions": {"gpu": "T4"}}


def test_compare_uses_the_control_and_ignores_the_grid_run(tmp_path: Path) -> None:
    selection = {"metric": "map50_95", "margin": 0.01}
    summary = tmp_path / "summary.json"
    summary.write_text(json.dumps({"runs": {"b": _result(0.90), "b_y": _result(0.99)}}))
    for name, score in [("b_control", 0.50), ("b_x", 0.52), ("b_y", 0.505)]:
        (tmp_path / name).mkdir()
        (tmp_path / name / "metrics.json").write_text(json.dumps(_result(score)))
    names = ["b_control", "b_x", "b_y"]
    results = load_results(tmp_path, names)
    reference = ("b_grid (reference)", load_reference(summary, "b"))
    table = compare(names[0], names[1:], results, reference, selection)
    assert table["selected"] == "b_x"  # the far better reference run cannot be chosen
    assert table["rows"][0]["val_map50"] == 0.90 and "delta" not in table["rows"][0]
    assert table["rows"][2]["delta"] == pytest.approx(0.02)

    del results["b_control"]
    table = compare(names[0], names[1:], results, ("b_grid (reference)", None), selection)
    assert table["selected"] is None and "delta" not in table["rows"][2]
    assert "TODO" in format_table(table)
