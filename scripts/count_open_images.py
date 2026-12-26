"""Count Open Images boxes for the plate class by streaming the official CSVs.

Nothing is stored except the counts, in results/open_images_plates.json. The
train file is large (a few GB are read).

Usage: python scripts/count_open_images.py
"""

import csv
import io
import json
import urllib.request

from anpr.config import REPO_ROOT

BASE = "https://storage.googleapis.com/openimages"
CLASSES = f"{BASE}/v7/oidv7-class-descriptions-boxable.csv"
BOXES = {
    "train": f"{BASE}/v6/oidv6-train-annotations-bbox.csv",
    "validation": f"{BASE}/v5/validation-annotations-bbox.csv",
    "test": f"{BASE}/v5/test-annotations-bbox.csv",
}
CLASS_NAME = "Vehicle registration plate"


def rows(url: str):
    with urllib.request.urlopen(url, timeout=120) as response:
        yield from csv.reader(io.TextIOWrapper(response, encoding="utf-8"))


def main() -> None:
    [class_id] = [r[0] for r in rows(CLASSES) if r[1] == CLASS_NAME]
    report = {"class": CLASS_NAME, "class_id": class_id, "splits": {}}
    for split, url in BOXES.items():
        data = rows(url)
        header = next(data)
        label, image = header.index("LabelName"), header.index("ImageID")
        boxes, images = 0, set()
        for row in data:
            if row[label] == class_id:
                boxes += 1
                images.add(row[image])
        report["splits"][split] = {"boxes": boxes, "images": len(images)}
        print(split, report["splits"][split], flush=True)
    out = REPO_ROOT / "results" / "open_images_plates.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
