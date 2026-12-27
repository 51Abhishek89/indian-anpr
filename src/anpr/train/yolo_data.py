"""Build the YOLO-format training and validation folders from the committed splits.

Images are found by content hash, so only those listed in splits/pool.csv (train,
tkm val) and splits/val.csv (saisirishan val) are used. No test image is exported.
"""

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from PIL import Image

from anpr.config import REPO_ROOT, load_config
from anpr.data.annotations import parse_voc
from anpr.data.hashing import md5_file
from anpr.data.index import load_rgb, pair_files
from anpr.data.pool import open_images, yolo_dataset

SPLITS = ["train", "val", "val_tkm"]


def yolo_lines(boxes: list, width: int, height: int) -> list[str]:
    """`0 cx cy w h` relative to the image, clipped to it. Empty boxes are dropped."""
    lines = []
    for box in boxes:
        x1, x2 = (min(max(v / width, 0.0), 1.0) for v in (box[0], box[2]))
        y1, y2 = (min(max(v / height, 0.0), 1.0) for v in (box[1], box[3]))
        if x2 > x1 and y2 > y1:
            values = ((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1)
            lines.append("0 " + " ".join(f"{v:.6f}" for v in values))
    return lines


def collect(raw: Path) -> dict[str, dict[str, tuple[Path, list]]]:
    """{split: {md5: (image path, boxes)}}. Raises if a listed image is missing."""
    config = load_config()
    pool = pd.read_csv(REPO_ROOT / "splits" / "pool.csv", keep_default_na=False)
    val = pd.read_csv(REPO_ROOT / "splits" / "val.csv", keep_default_na=False)
    wanted = {
        "train": set(pool.loc[pool["role"] == "train", "md5"]),
        "val_tkm": set(pool.loc[pool["role"] == "val", "md5"]),
        "val": set(val.loc[val["box_valid"], "md5"]),
    }
    found: dict[str, dict] = {name: {} for name in SPLITS}

    records = open_images(raw, config)
    records += yolo_dataset(raw, config, "gujarat") + yolo_dataset(raw, config, "tkm")
    for record in records:
        split = {"train": "train", "val": "val_tkm"}.get(record["role"])
        if split:
            path = raw / record["path"]
            digest = md5_file(path)
            if digest in wanted[split]:
                found[split][digest] = (path, record["boxes"])

    pairs, _, _ = pair_files(raw / config["datasets"]["saisirishan"]["dir"])
    for image, xml in pairs:
        digest = md5_file(image)
        if digest in wanted["val"]:
            box = parse_voc(xml).objects[0][1]
            found["val"][digest] = (image, [[box.xmin, box.ymin, box.xmax, box.ymax]])

    for split in SPLITS:
        missing = len(wanted[split]) - len(found[split])
        if missing:
            raise SystemExit(f"{split}: {missing} of {len(wanted[split])} images not found")
    return found


def export(raw: Path, out: Path) -> dict[str, dict[str, int]]:
    """Write images/, labels/, data.yaml (val) and data_tkm.yaml. Returns counts."""
    found = collect(raw)
    for folder in ("images", "labels"):  # no files left over from an earlier export
        shutil.rmtree(out / folder, ignore_errors=True)
    counts = {}
    for split, items in found.items():
        images, labels = out / "images" / split, out / "labels" / split
        images.mkdir(parents=True, exist_ok=True)
        labels.mkdir(parents=True, exist_ok=True)
        boxes_written = 0
        for digest, (path, boxes) in sorted(items.items()):
            target = images / f"{digest}{path.suffix.lower()}"
            with Image.open(path) as image:
                rotated = image.getexif().get(274, 1) != 1
                width, height = image.size
            if rotated:  # bake the EXIF rotation in, so every library agrees
                upright = load_rgb(path)
                width, height = upright.size
                upright.save(target, quality=95)
            else:
                shutil.copyfile(path, target)
            lines = yolo_lines(np.asarray(boxes, dtype=float).tolist(), width, height)
            boxes_written += len(lines)
            (labels / f"{digest}.txt").write_text("".join(f"{x}\n" for x in lines))
        counts[split] = {"images": len(items), "boxes": boxes_written}
    for name, split in [("data.yaml", "val"), ("data_tkm.yaml", "val_tkm")]:
        spec = {
            "path": out.resolve().as_posix(),
            "train": "images/train",
            "val": f"images/{split}",
            "names": {0: "plate"},
        }
        (out / name).write_text(yaml.safe_dump(spec, sort_keys=False))
    return counts
