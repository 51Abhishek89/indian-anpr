"""Index the permissive training sources and keep them clear of evaluation data.

Run after scripts/make_splits.py. Writes:
  data/processed/pool.csv    boxes, texts and paths (not committed)
  splits/pool.csv            content hash, source, role, group (committed)
  results/pool_summary.json

Removed from training roles: images that look like a saisirishan image or a
permissive evaluation image. Removed from OCR training: plate texts that occur
in saisirishan, including corrections made with scripts/check_labels.py.

Usage: python scripts/build_pool.py
"""

import concurrent.futures
import json

import numpy as np
import pandas as pd

from anpr.config import REPO_ROOT, load_config
from anpr.data.hashing import hamming, md5_file, phash
from anpr.data.index import load_rgb
from anpr.data.label_check import load_checks
from anpr.data.pool import build_records
from anpr.data.splits import UnionFind, near_duplicate_pairs

TRAIN_ROLES = {"train", "val_pretrain", "ocr_train", "unboxed"}


def main() -> None:
    config = load_config()
    raw = REPO_ROOT / config["raw_dir"]
    limit = config["dedup"]["phash_max_distance"]
    records = build_records(raw, config)

    def hashes(record: dict) -> tuple[str, int]:
        path = raw / record["path"]
        return md5_file(path), phash(np.asarray(load_rgb(path).convert("L")))

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        for record, (digest, value) in zip(records, pool.map(hashes, records), strict=True):
            record["md5"], record["phash"] = digest, value
    frame = pd.DataFrame(records)
    total = frame["dataset"].value_counts()
    frame = frame.drop_duplicates("md5").reset_index(drop=True)
    exact = (total - frame["dataset"].value_counts()).to_dict()

    values = [int(v) for v in frame["phash"]]
    uf = UnionFind(len(frame))
    first: dict[tuple[str, str], int] = {}
    for i, key in enumerate(zip(frame["dataset"], frame["local_group"], strict=True)):
        uf.union(i, first.setdefault(key, i))
    for i, j, _ in near_duplicate_pairs(values, limit):
        uf.union(i, j)
    frame["group"] = [uf.find(i) for i in range(len(frame))]

    evaluation = pd.read_csv(REPO_ROOT / "data" / "processed" / "index.csv", keep_default_na=False)
    held = [int(v) for v in evaluation["phash"]]
    matches_saisirishan = np.array([any(hamming(v, h) <= limit for h in held) for v in values])
    is_train = frame["role"].isin(TRAIN_ROLES).to_numpy()
    eval_groups = set(frame.loc[~frame["role"].isin(TRAIN_ROLES), "group"])
    matches_eval = is_train & frame["group"].isin(eval_groups).to_numpy()
    removed = matches_saisirishan | matches_eval

    checks = load_checks(REPO_ROOT / "data" / "labels" / "label_checks.csv")
    forbidden = set(evaluation["text"]) | {c.text for c in checks.values()}
    forbidden.discard("")
    texts_before = sum(len(t) for t in frame["texts"])
    frame["texts"] = [
        [t if t not in forbidden else "" for t in texts] if role in TRAIN_ROLES else texts
        for texts, role in zip(frame["texts"], frame["role"], strict=True)
    ]
    hidden = texts_before - sum(sum(bool(t) for t in texts) for texts in frame["texts"])

    frame = frame[~removed].reset_index(drop=True)
    stored = frame.assign(
        boxes=frame["boxes"].map(json.dumps), texts=frame["texts"].map(json.dumps)
    )
    stored.to_csv(REPO_ROOT / "data" / "processed" / "pool.csv", index=False)
    columns = ["md5", "dataset", "role", "group"]
    frame[columns].sort_values(["dataset", "md5"]).to_csv(
        REPO_ROOT / config["splits_dir"] / "pool.csv", index=False, lineterminator="\n"
    )

    role_groups = frame.groupby("group")["role"].apply(set)
    summary = {
        "phash_max_distance": limit,
        "exact_duplicates_removed": {k: int(v) for k, v in exact.items() if v},
        "removed_matching_saisirishan": int(matches_saisirishan.sum()),
        "removed_matching_permissive_eval": int((matches_eval & ~matches_saisirishan).sum()),
        "plate_texts_blanked_or_missing": int(hidden),
        "groups_in_both_train_and_eval_roles": int(
            sum(bool(r & TRAIN_ROLES) and bool(r - TRAIN_ROLES) for r in role_groups)
        ),
        "datasets": {
            f"{dataset}/{role}": {
                "images": len(part),
                "boxes": int(part["boxes"].map(len).sum()),
                "plate_texts": int(part["texts"].map(lambda t: sum(map(bool, t))).sum()),
                "groups": int(part["group"].nunique()),
            }
            for (dataset, role), part in frame.groupby(["dataset", "role"])
        },
    }
    out = REPO_ROOT / config["results_dir"] / "pool_summary.json"
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
