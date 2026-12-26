"""Manual label-quality review on a random sample.

`sheets` draws contact sheets of labelled crops into data/processed/review/ and
writes the sample to results/label_review.csv with an empty `verdict` column.
`summary` counts the verdicts into results/label_review_summary.json.

Verdicts: ok, text_wrong, box_wrong, unreadable.

Usage: python scripts/label_review.py {sheets,summary}
"""

import argparse
import json
import math

import pandas as pd
from PIL import Image, ImageDraw

from anpr.config import REPO_ROOT, load_config
from anpr.data.index import load_rgb

SAMPLE_SIZE = 200
PER_SHEET = 40
COLUMNS = 4
TILE = (360, 130)
VERDICTS = {"ok", "text_wrong", "box_wrong", "unreadable"}


def make_sheets() -> None:
    config = load_config()
    csv_path = REPO_ROOT / config["results_dir"] / "label_review.csv"
    if csv_path.exists():
        raise SystemExit(f"{csv_path} exists. Delete it first: it holds manual verdicts.")
    index = pd.read_csv(REPO_ROOT / "data" / "processed" / "index.csv")
    sample = index.sample(SAMPLE_SIZE, random_state=config["seed"]).reset_index(drop=True)
    out = REPO_ROOT / "data" / "processed" / "review"
    out.mkdir(parents=True, exist_ok=True)
    raw = REPO_ROOT / config["raw_dir"] / "saisirishan"
    for start in range(0, SAMPLE_SIZE, PER_SHEET):
        rows = math.ceil(PER_SHEET / COLUMNS)
        sheet = Image.new("RGB", (TILE[0] * COLUMNS, TILE[1] * rows), "gray")
        for slot, row in enumerate(sample.iloc[start : start + PER_SHEET].itertuples()):
            crop = load_rgb(raw / row.path).crop((row.xmin, row.ymin, row.xmax, row.ymax))
            scale = min((TILE[0] - 8) / crop.width, (TILE[1] - 24) / crop.height)
            crop = crop.resize((max(1, int(crop.width * scale)), max(1, int(crop.height * scale))))
            tile = Image.new("RGB", TILE, "white")
            tile.paste(crop, (4, 20))
            label = row.text if isinstance(row.text, str) else ""
            ImageDraw.Draw(tile).text(
                (4, 2), f"{start + slot}: {label}", fill="black", font_size=16
            )
            sheet.paste(tile, (TILE[0] * (slot % COLUMNS), TILE[1] * (slot // COLUMNS)))
        sheet.save(out / f"sheet_{start // PER_SHEET}.jpg", quality=90)
    sample[["md5", "source"]].assign(verdict="").to_csv(csv_path, index_label="n")


def summarise() -> None:
    results = REPO_ROOT / load_config()["results_dir"]
    review = pd.read_csv(results / "label_review.csv", keep_default_na=False)
    unknown = set(review["verdict"]) - VERDICTS
    if unknown:
        raise SystemExit(f"Missing or unknown verdicts: {unknown}")
    summary = {
        "sample_size": len(review),
        "verdicts": review["verdict"].value_counts().to_dict(),
        "by_source": {
            source: group["verdict"].value_counts().to_dict()
            for source, group in review.groupby("source")
        },
    }
    out = results / "label_review_summary.json"
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["sheets", "summary"])
    make_sheets() if parser.parse_args().command == "sheets" else summarise()
