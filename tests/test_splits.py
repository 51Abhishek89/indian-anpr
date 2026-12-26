from pathlib import Path

import numpy as np
import pandas as pd

from anpr.data.hashing import hamming, phash
from anpr.data.index import pair_files, video_id
from anpr.data.splits import assign_groups, near_duplicate_pairs, split_groups

FRACTIONS = {"train": 0.7, "val": 0.15, "test": 0.15}


def test_video_id() -> None:
    assert video_id("video10_110.jpg") == "video10"
    assert video_id("car-wbs-XX01YZ0000_00000.png") == ""


def test_pair_files_reports_orphans(tmp_path: Path) -> None:
    for name in ["a.jpg", "a.xml", "b.xml", "c.png"]:
        (tmp_path / name).write_bytes(b"")
    pairs, orphan_xml, orphan_images = pair_files(tmp_path)
    assert [(i.name, x.name) for i, x in pairs] == [("a.jpg", "a.xml")]
    assert [p.name for p in orphan_xml] == ["b.xml"]
    assert [p.name for p in orphan_images] == ["c.png"]


def test_phash_is_robust_to_brightness_but_not_content() -> None:
    rng = np.random.default_rng(0)
    first = rng.integers(0, 200, (8, 8)).astype(np.uint8).repeat(16, 0).repeat(16, 1)
    second = rng.integers(0, 200, (8, 8)).astype(np.uint8).repeat(16, 0).repeat(16, 1)
    assert hamming(phash(first), phash(first + 20)) <= 4
    assert hamming(phash(first), phash(second)) > 10


def test_near_duplicate_pairs() -> None:
    assert near_duplicate_pairs([0b0000, 0b0001, 0b1111], 1) == [(0, 1, 1)]


def test_groups_link_transitively() -> None:
    index = pd.DataFrame(
        {
            "md5": ["a", "b", "c", "d", "e"],
            "video": ["video1", "video1", "", "", ""],
            "text": ["XX01YZ0000", "XX02YZ0000", "XX02YZ0000", "MODELNAME", "MODELNAME"],
            "phash": [0, 0xFFFF, 0xFFFF0000, 0xFF00FF00000000, 0x0F0F0F0F00000000],
        }
    )
    groups = assign_groups(index, max_distance=2)
    assert groups[0] == groups[1] == groups[2]
    assert groups[3] != groups[4]


def test_split_keeps_groups_together_and_is_reproducible() -> None:
    groups = [i // 3 for i in range(600)]
    strata = ["a" if i < 300 else "b" for i in range(600)]
    result = split_groups(groups, strata, FRACTIONS, seed=1)
    assert result == split_groups(groups, strata, FRACTIONS, seed=1)
    frame = pd.DataFrame({"group": groups, "split": result, "stratum": strata})
    assert frame.groupby("group")["split"].nunique().max() == 1
    shares = frame.groupby("stratum")["split"].value_counts(normalize=True)
    for (_, split), share in shares.items():
        assert abs(share - FRACTIONS[split]) < 0.02
