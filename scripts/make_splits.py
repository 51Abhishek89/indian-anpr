"""Index saisirishan (evaluation only), group it and write leakage-safe splits.

Writes:
  data/processed/index.csv   full table with paths and plate text (not committed)
  splits/{val,test}.csv        content hashes only (committed)
  results/split_summary.json

Usage: python scripts/make_splits.py [--config configs/data.yaml]
"""

import argparse
import json

import pandas as pd

from anpr.config import REPO_ROOT, load_config
from anpr.data.index import build_index
from anpr.data.splits import assign_groups, near_duplicate_pairs, split_groups


def describe(part: pd.DataFrame) -> dict:
    return {
        "images": len(part),
        "images_with_usable_box": int(part["box_valid"].sum()),
        "with_valid_text": int(part["text_valid"].sum()),
        "groups": int(part["group"].nunique()),
        "by_source": part["source"].value_counts().to_dict(),
        "videos": int(part["video"].replace("", None).nunique()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/data.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    max_distance = config["dedup"]["phash_max_distance"]

    everything = build_index(REPO_ROOT / config["raw_dir"] / "saisirishan")
    # Group before dropping exact copies, so a copy's video id or label still links.
    everything["group"] = assign_groups(everything, max_distance)
    index = everything.drop_duplicates("md5").reset_index(drop=True)
    index.loc[index["md5"].isin(config["labels"]["bad_boxes"]), "box_valid"] = False
    index["split"] = split_groups(
        index["group"].tolist(), index["source"].tolist(), config["splits"], config["seed"]
    )

    # Merge the old train and test parts into the detection test set. The old
    # test part alone stays the main OCR test.
    index["ocr_test"] = index["split"] == "test"
    index.loc[index["split"] == "train", "split"] = "test"

    processed = REPO_ROOT / "data" / "processed"
    processed.mkdir(parents=True, exist_ok=True)
    index.to_csv(processed / "index.csv", index=False)

    splits_dir = REPO_ROOT / config["splits_dir"]
    splits_dir.mkdir(exist_ok=True)
    columns = ["md5", "source", "group", "text_valid", "box_valid", "ocr_test"]
    for name in ["val", "test"]:
        part = index[index["split"] == name].sort_values("md5")
        part[columns].to_csv(splits_dir / f"{name}.csv", index=False, lineterminator="\n")

    near = near_duplicate_pairs([int(h) for h in index["phash"]], max_distance)
    split_of = index["split"].tolist()
    text_splits = index[index["text_valid"]].groupby("text")["split"].nunique()
    video_splits = index[index["video"] != ""].groupby("video")["split"].nunique()
    group_splits = index.groupby("group")["split"].nunique()
    summary = {
        "seed": config["seed"],
        "phash_max_distance": max_distance,
        "labelled_files": len(everything),
        "exact_duplicates_removed": len(everything) - len(index),
        "images": len(index),
        "images_with_bad_box": int((~index["box_valid"]).sum()),
        "groups": int(index["group"].nunique()),
        "videos": int(video_splits.size),
        "near_duplicate_pairs": len(near),
        "leakage_checks_val_vs_test": {
            "groups_in_both": int((group_splits > 1).sum()),
            "near_duplicate_pairs_across": sum(split_of[i] != split_of[j] for i, j, _ in near),
            "plate_texts_in_both": int((text_splits > 1).sum()),
            "videos_in_both": int((video_splits > 1).sum()),
        },
        "splits": {name: describe(index[index["split"] == name]) for name in ["val", "test"]},
        "ocr_test": describe(index[index["ocr_test"]]),
    }
    results = REPO_ROOT / config["results_dir"]
    results.mkdir(exist_ok=True)
    (results / "split_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
