"""Index the permissively licensed sources that models may be trained on.

Each record: dataset, role, path (relative to the raw directory), boxes in
pixels, plate texts, and a `local_group` naming related images within a source.
"""

import csv
import json
import re
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import Any

from PIL import Image

from anpr.data.annotations import parse_yolo
from anpr.data.index import IMAGE_SUFFIXES
from anpr.data.xlsx import read_xlsx
from anpr.plates import is_indian_format, normalise_plate

_STAMP = re.compile(r"(\d{8}_\d{6})")
_FRAME = re.compile(r"frame-(\d+)")
_BAPATLA_OWN = re.compile(r"^y \(\d+\)$")  # the only series that is the authors' own


def time_groups(names: list[str], gap_seconds: float) -> list[str]:
    """Group `..YYYYMMDD_HHMMSS..` names into bursts. Others stand alone."""
    stamps = {}
    for name in names:
        match = _STAMP.search(name)
        if match:
            stamps[name] = datetime.strptime(match.group(1), "%Y%m%d_%H%M%S")
    result, previous, burst = {}, None, 0
    for name in sorted(stamps, key=stamps.get):
        if previous is None or (stamps[name] - previous).total_seconds() > gap_seconds:
            burst += 1
        previous = stamps[name]
        result[name] = f"burst{burst}"
    return [result.get(name, name) for name in names]


def frame_groups(paths: list[Path], gap: int) -> list[str]:
    """Group video frames whose numbers are within `gap` of the previous frame."""
    keys = [(p.parent.name, int(_FRAME.search(p.stem).group(1))) for p in paths]
    result, previous, run = {}, None, 0
    for video, frame in sorted(keys):
        if previous is None or video != previous[0] or frame - previous[1] > gap:
            run += 1
        previous = (video, frame)
        result[video, frame] = f"pass{run}"
    return [result[key] for key in keys]


def _record(raw: Path, path: Path, **fields: Any) -> dict[str, Any]:
    base = {"path": path.relative_to(raw).as_posix(), "boxes": [], "texts": []}
    return base | fields


def _yolo_boxes(label: Path, image: Path) -> list[list[float]]:
    with Image.open(image) as opened:
        width, height = opened.size
        if opened.getexif().get(274, 1) in (5, 6, 7, 8):  # rotated by 90 degrees
            width, height = height, width
    return [
        [round(v, 1) for v in (b.xmin, b.ymin, b.xmax, b.ymax)]
        for b in parse_yolo(label, width, height)
    ]


def _yolo_source(raw: Path, directory: Path, dataset: str) -> Iterator[tuple[Path, list]]:
    """Images that have a YOLO label file of the same stem anywhere below `directory`."""
    labels = {p.stem: p for p in directory.rglob("*.txt") if p.stem != "classes"}
    for image in sorted(directory.rglob("*")):
        is_image = image.suffix.lower() in IMAGE_SUFFIXES and "plates" not in image.parts
        if is_image and image.stem in labels:
            yield image, _yolo_boxes(labels[image.stem], image)


def open_images(raw: Path, config: dict) -> list[dict]:
    directory = raw / config["datasets"]["openimages"]["dir"]
    by_image: dict[tuple[str, str], list[dict]] = {}
    with (directory / "boxes.csv").open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            by_image.setdefault((row["split"], row["ImageID"]), []).append(row)
    records = []
    for (split, image_id), rows in sorted(by_image.items()):
        path = directory / split / f"{image_id}.jpg"
        # A "group of" box hides individual plates, and a drawing is not a photo.
        if not path.exists() or any(r["IsGroupOf"] == "1" or r["IsDepiction"] == "1" for r in rows):
            continue
        with Image.open(path) as image:
            width, height = image.size
        boxes = [
            [
                round(float(r["XMin"]) * width, 1),
                round(float(r["YMin"]) * height, 1),
                round(float(r["XMax"]) * width, 1),
                round(float(r["YMax"]) * height, 1),
            ]
            for r in rows
        ]
        role = config["roles"][f"openimages_{split}"]
        records.append(
            _record(raw, path, dataset="openimages", role=role, boxes=boxes, local_group=image_id)
        )
    return records


def yolo_dataset(raw: Path, config: dict, name: str) -> list[dict]:
    directory = raw / config["datasets"][name]["dir"]
    items = list(_yolo_source(raw, directory, name))
    paths = [image for image, _ in items]
    if name == "deepakat":
        groups = frame_groups(paths, config["grouping"]["frame_gap"])
    else:
        groups = time_groups([p.name for p in paths], config["grouping"]["burst_seconds"])
    return [
        _record(
            raw,
            image,
            dataset=name,
            role=config["roles"][name],
            boxes=boxes,
            local_group=group,
        )
        for (image, boxes), group in zip(items, groups, strict=True)
    ]


def witvix(raw: Path, config: dict) -> list[dict]:
    directory = raw / config["datasets"]["witvix"]["dir"]
    coco = json.loads(next(directory.rglob("annotations_coco.json")).read_text(encoding="utf-8"))
    names = {image["id"]: Path(image["file_name"]).name for image in coco["images"]}
    annotations: dict[str, list[dict]] = {}
    for item in coco["annotations"]:
        annotations.setdefault(names[item["image_id"]], []).append(item)
    records = []
    for name, items in sorted(annotations.items()):
        path = next(directory.rglob(name))
        boxes = [[x, y, x + w, y + h] for x, y, w, h in (i["bbox"] for i in items)]
        texts = [normalise_plate(i["attributes"].get("plate_text", "")) for i in items]
        records.append(
            _record(
                raw,
                path,
                dataset="witvix",
                role=config["roles"]["witvix"],
                boxes=boxes,
                texts=texts,
                local_group=name,
            )
        )
    return records


def spreadsheet_key(name: str) -> str:
    """The Bapatla sheet says `y1` where the file is `y (1).jpg`."""
    return re.sub(r"[\s()]", "", Path(name.strip()).stem).lower()


def bapatla(raw: Path, config: dict) -> list[dict]:
    directory = raw / config["datasets"]["bapatla"]["dir"]
    sheet = read_xlsx(next(directory.rglob("number_plate.xlsx")))[1:]
    labels = {spreadsheet_key(r.get("A", "")): normalise_plate(r.get("B", "")) for r in sheet}
    records = []
    for path in sorted(directory.rglob("*")):
        if path.suffix.lower() not in IMAGE_SUFFIXES or not _BAPATLA_OWN.match(path.stem):
            continue
        text = labels.get(spreadsheet_key(path.name), "")
        records.append(
            _record(
                raw,
                path,
                dataset="bapatla",
                role=config["roles"]["bapatla"],
                texts=[text] if is_indian_format(text) else [],
                local_group=text if is_indian_format(text) else path.name,
            )
        )
    return records


def build_records(raw: Path, config: dict) -> list[dict]:
    records = open_images(raw, config)
    for name in ("gujarat", "tkm", "deepakat"):
        records += yolo_dataset(raw, config, name)
    return records + witvix(raw, config) + bapatla(raw, config)
