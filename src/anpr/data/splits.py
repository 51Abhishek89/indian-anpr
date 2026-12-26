"""Group related images and split by group, so nothing related crosses splits."""

import random
from collections.abc import Hashable, Iterable, Sequence

import numpy as np
import pandas as pd

from anpr.data.hashing import hamming


class UnionFind:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))

    def find(self, item: int) -> int:
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, a: int, b: int) -> None:
        self.parent[self.find(a)] = self.find(b)


def near_duplicate_pairs(hashes: Sequence[int], max_distance: int) -> list[tuple[int, int, int]]:
    """All (i, j, distance) with i < j and Hamming distance <= max_distance.

    Quadratic, which is fine for a few thousand images.
    """
    pairs = []
    for i, first in enumerate(hashes):
        for j in range(i + 1, len(hashes)):
            distance = hamming(first, hashes[j])
            if distance <= max_distance:
                pairs.append((i, j, distance))
    return pairs


def _union_equal(uf: UnionFind, keys: Iterable[Hashable | None]) -> None:
    first_seen: dict[Hashable, int] = {}
    for index, key in enumerate(keys):
        if key is not None:
            uf.union(index, first_seen.setdefault(key, index))


def _is_plate_key(text: str) -> bool:
    """Ignore labels such as car model names when grouping by plate text."""
    return len(text) >= 6 and sum(c.isdigit() for c in text) >= 3


def assign_groups(index: pd.DataFrame, max_distance: int) -> np.ndarray:
    """Group id per row. Rows are linked by content, video, plate text or look."""
    uf = UnionFind(len(index))
    _union_equal(uf, index["md5"])
    _union_equal(uf, [v or None for v in index["video"]])
    _union_equal(uf, [t if _is_plate_key(t) else None for t in index["text"]])
    hashes = [int(h) for h in index["phash"]]
    for i, j, _ in near_duplicate_pairs(hashes, max_distance):
        uf.union(i, j)
    roots = [uf.find(i) for i in range(len(index))]
    ids = {root: n for n, root in enumerate(dict.fromkeys(roots))}
    return np.array([ids[r] for r in roots])


def split_groups(
    groups: Sequence[int],
    strata: Sequence[str],
    fractions: dict[str, float],
    seed: int,
) -> list[str]:
    """Assign whole groups to splits, balancing each stratum.

    Groups are placed largest first, each into the split that is furthest below
    its target row count for the group's majority stratum.
    """
    members: dict[int, list[int]] = {}
    for row, group in enumerate(groups):
        members.setdefault(group, []).append(row)
    totals = pd.Series(list(strata)).value_counts().to_dict()
    filled = {(s, stratum): 0 for s in fractions for stratum in totals}

    order = sorted(members)
    random.Random(seed).shuffle(order)
    order.sort(key=lambda g: len(members[g]), reverse=True)

    result = [""] * len(groups)
    for group in order:
        labels = [strata[row] for row in members[group]]
        main = max(sorted(set(labels)), key=labels.count)
        split = max(fractions, key=lambda s: fractions[s] * totals[main] - filled[s, main])
        for row in members[group]:
            result[row] = split
            filled[split, strata[row]] += 1
    return result
