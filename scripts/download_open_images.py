"""Download Open Images photos that contain a vehicle registration plate.

Writes to data/raw/openimages/:
  boxes.csv         one row per plate box (split, image id, relative coordinates, flags)
  attribution.csv   author, licence and source page per image, needed for CC BY
  <split>/<id>.jpg

Images with a non-zero or missing rotation value are skipped: it is unclear which
orientation their boxes refer to.

Usage: python scripts/download_open_images.py [--splits train validation]
"""

import argparse
import concurrent.futures
import csv
import io
import re
import urllib.request

from anpr.config import REPO_ROOT

META = "https://storage.googleapis.com/openimages"
CLASSES = f"{META}/v7/oidv7-class-descriptions-boxable.csv"
BOXES = {
    "train": f"{META}/v6/oidv6-train-annotations-bbox.csv",
    "validation": f"{META}/v5/validation-annotations-bbox.csv",
}
INFO = {
    "train": f"{META}/2018_04/train/train-images-boxable-with-rotation.csv",
    "validation": f"{META}/2018_04/validation/validation-images-with-rotation.csv",
}
IMAGE = "https://s3.amazonaws.com/open-images-dataset/{split}/{image_id}.jpg"
FLAGS = ["IsOccluded", "IsTruncated", "IsGroupOf", "IsDepiction"]
_ID = re.compile(r"^[0-9a-f]{16}$")


def rows(url: str):
    with urllib.request.urlopen(url, timeout=120) as response:
        yield from csv.DictReader(io.TextIOWrapper(response, encoding="utf-8"))


def fetch(job: tuple[str, str]) -> bool:
    split, image_id = job
    target = REPO_ROOT / "data" / "raw" / "openimages" / split / f"{image_id}.jpg"
    if target.exists():
        return True
    for _ in range(3):
        try:
            url = IMAGE.format(split=split, image_id=image_id)
            with urllib.request.urlopen(url, timeout=60) as response:
                data = response.read()
            temporary = target.with_suffix(".part")
            temporary.write_bytes(data)
            temporary.replace(target)
            return True
        except OSError:
            continue
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", nargs="+", default=["train", "validation"])
    args = parser.parse_args()
    out = REPO_ROOT / "data" / "raw" / "openimages"
    with urllib.request.urlopen(CLASSES, timeout=120) as response:
        table = csv.reader(io.TextIOWrapper(response, encoding="utf-8"))
        [class_id] = [r[0] for r in table if r[1] == "Vehicle registration plate"]

    boxes, info = [], []
    for split in args.splits:
        found = []
        for row in rows(BOXES[split]):
            if row["LabelName"] == class_id and _ID.match(row["ImageID"]):
                keep = {k: row[k] for k in ["ImageID", "XMin", "XMax", "YMin", "YMax", *FLAGS]}
                found.append({"split": split, **keep})
        wanted = {r["ImageID"] for r in found}
        upright = set()
        for row in rows(INFO[split]):
            if row["ImageID"] in wanted and row["Rotation"] in ("0", "0.0"):
                upright.add(row["ImageID"])
                columns = ["ImageID", "License", "Author", "Title", "OriginalLandingURL"]
                info.append({"split": split, **{k: row[k] for k in columns}})
        boxes += [r for r in found if r["ImageID"] in upright]
        print(f"{split}: {len(wanted)} images with plates, {len(upright)} upright", flush=True)

    out.mkdir(parents=True, exist_ok=True)
    for name, table in [("boxes", boxes), ("attribution", info)]:
        with (out / f"{name}.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)

    jobs = sorted({(r["split"], r["ImageID"]) for r in boxes})
    for split in args.splits:
        (out / split).mkdir(exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
        done = 0
        for ok in pool.map(fetch, jobs):
            done += ok
    print(f"downloaded {done} of {len(jobs)} images")


if __name__ == "__main__":
    main()
