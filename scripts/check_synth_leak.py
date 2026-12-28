"""Check that no synthetic training plate is a val or test plate, hand corrections
included. The corrections stay on this laptop, so the check runs here: it
regenerates every plate text the training runs will draw.

Writes results/ocr_synth_leak_check.json (counts only).

Usage: python scripts/check_synth_leak.py
"""

import json

import pandas as pd

from anpr.config import REPO_ROOT, load_config
from anpr.ocr.data import SYNTH_VAL_OFFSET, saisirishan_texts
from anpr.ocr.text import sample_parts


def main() -> None:
    config = load_config("configs/ocr.yaml")
    train, seed = config["train"], config["seed"]
    share = config["synth"]["bharat_share"]
    # What Kaggle excludes: the original labels. What must not appear: also the
    # hand-corrected val and test texts.
    original = saisirishan_texts(REPO_ROOT / load_config()["raw_dir"])
    labels = pd.read_csv(
        REPO_ROOT / "data" / "processed" / "ocr_labels.csv", keep_default_na=False, dtype=str
    )
    held = original | set(labels["text"]) - {""}
    total = train["epochs"] * train["samples_per_epoch"]
    indices = [range(total), range(SYNTH_VAL_OFFSET, SYNTH_VAL_OFFSET + train["synth_val"])]
    collisions = sum(
        "".join(sample_parts(seed, i, original, share)) in held for part in indices for i in part
    )
    result = {
        "seed": seed,
        "texts_generated": sum(len(part) for part in indices),
        "val_and_test_label_texts": int((labels["text"] != "").sum()),
        "collisions_with_saisirishan_or_corrected_labels": collisions,
    }
    text = json.dumps(result, indent=2)
    (REPO_ROOT / "results" / "ocr_synth_leak_check.json").write_text(text + "\n", "utf-8")
    print(text)


if __name__ == "__main__":
    main()
