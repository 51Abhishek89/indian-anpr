from pathlib import Path

from anpr.data.pool import frame_groups, spreadsheet_key, time_groups


def test_time_groups_splits_on_gaps() -> None:
    names = ["a_20230101_100000.jpg", "20230101_100020ll.jpg", "20230101_100200.jpg", "x.jpg"]
    groups = time_groups(names, 30)
    assert groups[0] == groups[1] != groups[2]
    assert groups[3] == "x.jpg"


def test_frame_groups_are_per_video() -> None:
    paths = [Path(p) for p in ["v1/frame-5.jpg", "v1/frame-30.jpg", "v1/frame-200.jpg"]]
    paths.append(Path("v2/frame-35.jpg"))
    groups = frame_groups(paths, 30)
    assert groups[0] == groups[1]
    assert len({groups[0], groups[2], groups[3]}) == 3


def test_spreadsheet_key() -> None:
    assert spreadsheet_key("y (12).jpg") == spreadsheet_key("y12") == "y12"
