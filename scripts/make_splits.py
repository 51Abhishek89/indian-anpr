"""Index the primary dataset, de-duplicate, group and write leakage-safe splits.

Writes:
  data/processed/index.csv   full table with paths and plate text (not committed)
  splits/{train,val,test}.csv   content hashes only (committed)
  results/split_summary.json

Usage: python scripts/make_splits.py [--config configs/data.yaml]
"""

import argparse
import json

from anpr.config import REPO_ROOT, load_config
from anpr.data.index import build_index
from anpr.data.splits import assign_groups, near_duplicate_pairs, split_groups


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

    processed = REPO_ROOT / "data" / "processed"
    processed.mkdir(parents=True, exist_ok=True)
    index.to_csv(processed / "index.csv", index=False)

    splits_dir = REPO_ROOT / config["splits_dir"]
    splits_dir.mkdir(exist_ok=True)
    columns = ["md5", "source", "group", "text_valid", "box_valid"]
    for name in config["splits"]:
        part = index[index["split"] == name].sort_values("md5")
        part[columns].to_csv(splits_dir / f"{name}.csv", index=False, lineterminator="\n")

    near = near_duplicate_pairs([int(h) for h in index["phash"]], max_distance)
    split_of = index["split"].tolist()
    text_splits = index[index["text_valid"]].groupby("text")["split"].nunique()
    video_splits = index[index["video"] != ""].groupby("video")["split"].nunique()
    summary = {
        "seed": config["seed"],
        "phash_max_distance": max_distance,
        "labelled_files": len(everything),
        "exact_duplicates_removed": len(everything) - len(index),
        "images": len(index),
        "images_with_bad_box": int((~index["box_valid"]).sum()),
        "groups": int(index["group"].nunique()),
        "largest_group": int(index["group"].value_counts().max()),
        "videos": int(video_splits.size),
        "near_duplicate_pairs": len(near),
        "leakage_checks": {
            "near_duplicate_pairs_across_splits": sum(
                split_of[i] != split_of[j] for i, j, _ in near
            ),
            "plate_texts_in_multiple_splits": int((text_splits > 1).sum()),
            "videos_in_multiple_splits": int((video_splits > 1).sum()),
        },
        "splits": {
            name: {
                "images": int((index["split"] == name).sum()),
                "groups": int(index.loc[index["split"] == name, "group"].nunique()),
                "with_valid_text": int(index.loc[index["split"] == name, "text_valid"].sum()),
                "by_source": index.loc[index["split"] == name, "source"].value_counts().to_dict(),
                "videos": int(
                    index.loc[index["split"] == name, "video"].replace("", None).nunique()
                ),
            }
            for name in config["splits"]
        },
    }
    results = REPO_ROOT / config["results_dir"]
    results.mkdir(exist_ok=True)
    (results / "split_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
