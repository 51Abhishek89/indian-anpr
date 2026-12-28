"""Pick the epoch of a CRNN run on val, with hand-checked labels and the baseline
preprocessing, and copy it to weights/.

Writes results/ocr_crnn_<run>_epochs.csv.

Usage: python scripts/select_crnn.py --run-dir data/kaggle_ocr/ocr/synth --run synth
"""

import argparse
import csv
import shutil
from pathlib import Path

import numpy as np

from anpr.config import REPO_ROOT, load_config
from anpr.data.index import load_rgb
from anpr.ocr import crnn
from anpr.ocr.data import crop, eval_rows
from anpr.ocr.preprocess import prepare, to_input
from anpr.ocr.scoring import score


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument(
        "--run", required=True, choices=list(load_config("configs/ocr.yaml")["runs"])
    )
    args = parser.parse_args()
    config = load_config("configs/ocr.yaml")
    shape, baseline = config["input"], config["evaluate"]["baseline"]
    epochs = sorted(args.run_dir.glob("epoch_*.pt"))
    if not epochs:
        parser.error(f"no epoch_*.pt in {args.run_dir}")

    rows = eval_rows("val")
    inputs = np.stack(
        [
            to_input(
                prepare(crop(np.asarray(load_rgb(r["path"])), r["box"]), baseline),
                shape["height"],
                shape["width"],
            )
            for r in rows
        ]
    )
    truths, groups = [r["text"] for r in rows], [r["group"] for r in rows]
    table = []
    for path in epochs:
        model = crnn.load(path)
        batches = range(0, len(rows), 32)
        texts = [t for i in batches for t in crnn.read(model, inputs[i : i + 32])]
        result = score(truths, texts, groups, samples=1)
        row = {
            "epoch": path.stem,
            "val_exact": result["exact_match"]["value"],
            "val_cer": result["cer"]["value"],
        }
        table.append(row)
        print(row, flush=True)

    best = max(table, key=lambda r: (r["val_exact"], -r["val_cer"]))
    weights = REPO_ROOT / "weights" / f"crnn_{args.run}.pt"
    weights.parent.mkdir(exist_ok=True)
    shutil.copyfile(args.run_dir / f"{best['epoch']}.pt", weights)
    out = REPO_ROOT / "results" / f"ocr_crnn_{args.run}_epochs.csv"
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(best))
        writer.writeheader()
        writer.writerows(table)
    print(f"selected {best['epoch']}, copied to {weights}")


if __name__ == "__main__":
    main()
