"""The labelled image sets used to train and evaluate detectors."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from anpr.config import REPO_ROOT
from anpr.data.index import load_rgb


@dataclass(frozen=True)
class Item:
    path: Path
    boxes: np.ndarray  # (N, 4)
    group: str


def load_gray(path: Path) -> np.ndarray:
    return np.asarray(load_rgb(path).convert("L"))


def load_sets(raw: Path | None = None) -> dict[str, list[Item]]:
    """Needs data/processed/{index,pool}.csv (make_splits.py, build_pool.py).

    train           Open Images train and Gujarat
    val             saisirishan val (tuning)
    val_tkm         tkm
    test            saisirishan old train and test (evaluation only)
    test_one_camera deepakat
    """
    raw = raw or REPO_ROOT / "data" / "raw"
    processed = REPO_ROOT / "data" / "processed"
    index = pd.read_csv(processed / "index.csv", keep_default_na=False)
    pool = pd.read_csv(processed / "pool.csv", keep_default_na=False)

    sets: dict[str, list[Item]] = {}
    for split, name in [("val", "val"), ("test", "test")]:
        part = index[(index["split"] == split) & index["box_valid"]]
        sets[name] = [
            Item(
                raw / "saisirishan" / row.path,
                np.array([[row.xmin, row.ymin, row.xmax, row.ymax]], dtype=float),
                str(row.group),
            )
            for row in part.itertuples()
        ]
    for role, name in [
        ("train", "train"),
        ("val", "val_tkm"),
        ("test_one_camera", "test_one_camera"),
    ]:
        sets[name] = [
            Item(
                raw / row.path,
                np.array(json.loads(row.boxes), dtype=float).reshape(-1, 4),
                str(row.group),
            )
            for row in pool[pool["role"] == role].itertuples()
        ]
    return sets
