"""Audit licence-friendly candidate datasets and their overlap with saisirishan.

Writes counts only to results/candidate_audit.json. Candidates are expected under
data/raw/candidates/<name>/ (see configs/candidates.yaml for where each comes
from). The Zenodo archive must be extracted to bapatla/extracted/.

Usage: python scripts/audit_candidates.py
"""

import json
import re
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from PIL import Image

from anpr.config import REPO_ROOT, load_config
from anpr.data.hashing import hamming, md5_file, phash
from anpr.data.index import IMAGE_SUFFIXES, load_rgb
from anpr.plates import is_indian_format, normalise_plate

_NS = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


def read_xlsx(path: Path) -> list[dict[str, str]]:
    """First worksheet as {column letter: value} rows, using the standard library."""
    with zipfile.ZipFile(path) as book:
        shared = [
            "".join(t.text or "" for t in item.iterfind(".//s:t", _NS))
            for item in ET.fromstring(book.read("xl/sharedStrings.xml")).iterfind("s:si", _NS)
        ]
        sheet = ET.fromstring(book.read("xl/worksheets/sheet1.xml"))
    rows = []
    for row in sheet.iterfind(".//s:row", _NS):
        values = {}
        for cell in row.iterfind("s:c", _NS):
            value = cell.findtext("s:v", default="", namespaces=_NS)
            if value and cell.get("t") == "s":
                value = shared[int(value)]
            values[re.sub(r"\d", "", cell.get("r", ""))] = value
        rows.append(values)
    return rows


def images_in(root: Path) -> list[Path]:
    """Scene images only: witvix ships ready-made crops in `plates/`."""
    return sorted(
        p for p in root.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES and "plates" not in p.parts
    )


def hashes(paths: list[Path]) -> list[int]:
    return [phash(np.asarray(load_rgb(p).convert("L"))) for p in paths]


def has_camera_exif(path: Path) -> bool:
    with Image.open(path) as image:
        return 271 in image.getexif()


def yolo_counts(root: Path, images: list[Path]) -> dict[str, int]:
    stems = {p.stem for p in images}
    labels = [p for p in root.rglob("*.txt") if p.stem in stems]
    boxes = sum(
        len(line.split()) >= 5
        for p in labels
        for line in p.read_text(encoding="utf-8", errors="ignore").splitlines()
    )
    return {"images_with_box_file": len(labels), "boxes": int(boxes)}


def voc_counts(root: Path) -> dict[str, int]:
    files = sorted(root.rglob("*.xml"))
    boxes = texts = 0
    for path in files:
        for obj in ET.parse(path).getroot().findall("object"):
            boxes += obj.find("bndbox") is not None
            texts += any(
                a.findtext("name") == "number_plate_text" and (a.findtext("value") or "").strip()
                for a in obj.iterfind("attributes/attribute")
            )
    return {"images_with_box_file": len(files), "boxes": boxes, "boxes_with_text": texts}


def coco_text_counts(root: Path) -> dict[str, int]:
    data = json.loads(next(root.rglob("annotations_coco.json")).read_text(encoding="utf-8"))
    texts = [a.get("attributes", {}).get("plate_text", "") for a in data["annotations"]]
    return {"boxes_with_text": sum(bool(t) for t in texts)}


def _key(name: str) -> str:
    """The sheet says `y1` where the file is `y (1).jpg`."""
    return re.sub(r"[\s()]", "", Path(name.strip()).stem).lower()


def bapatla_text_counts(root: Path, images: list[Path], copied: set[Path]) -> dict[str, int]:
    rows = read_xlsx(next(root.rglob("number_plate.xlsx")))[1:]
    labels = {_key(r.get("A", "")): r.get("B", "") for r in rows}
    valid = [p for p in images if is_indian_format(labels.get(_key(p.name), ""))]
    return {
        "label_rows": len(rows),
        "images_with_a_label_row": sum(_key(p.name) in labels for p in images),
        "images_with_valid_text": len(valid),
        "unique_valid_plates": len({normalise_plate(labels[_key(p.name)]) for p in valid}),
        "valid_text_images_not_matching_saisirishan": sum(p not in copied for p in valid),
        "camera_exif_images_with_valid_text": sum(has_camera_exif(p) for p in valid),
    }


def bapatla_series(images: list[Path], copied: set[Path]) -> dict[str, dict[str, int]]:
    """The archive mixes sources, visible in three file naming schemes."""
    sheet = next((REPO_ROOT / "data/raw/candidates/bapatla").rglob("number_plate.xlsx"))
    labels = {_key(r.get("A", "")): normalise_plate(r.get("B", "")) for r in read_xlsx(sheet)[1:]}
    result: dict[str, dict[str, int]] = {}
    for path in images:
        match = re.match(r"(y|C) \(\d+\)", path.stem)
        entry = result.setdefault(
            match.group(1) if match else "state_named",
            dict.fromkeys(
                [
                    "images",
                    "matching_saisirishan",
                    "camera_exif",
                    "ap_plates",
                    "own_with_valid_text",
                ],
                0,
            ),
        )
        text = labels.get(_key(path.name), "")
        entry["images"] += 1
        entry["matching_saisirishan"] += path in copied
        entry["camera_exif"] += has_camera_exif(path)
        entry["ap_plates"] += text.startswith("AP")
        entry["own_with_valid_text"] += path not in copied and is_indian_format(text)
    return result


def main() -> None:
    config = load_config("configs/candidates.yaml")
    limit = load_config()["dedup"]["phash_max_distance"]
    raw = REPO_ROOT / "data" / "raw"
    reference = hashes(images_in(raw / "saisirishan"))
    report: dict = {"phash_max_distance": limit, "datasets": {}}
    for name in config["datasets"]:
        root = raw / "candidates" / name
        images = images_in(root)
        copied = {
            path
            for path, value in zip(images, hashes(images), strict=True)
            if any(hamming(value, other) <= limit for other in reference)
        }
        camera = {p for p in images if has_camera_exif(p)}
        entry = {
            "images": len(images),
            "unique_md5": len({md5_file(p) for p in images}),
            "images_matching_saisirishan": len(copied),
            "images_with_camera_exif": len(camera),
            "camera_exif_and_not_matching": len(camera - copied),
        }
        if name in ("deepakat", "gujarat", "tkm", "witvix"):
            entry.update(yolo_counts(root, images))
        if name == "datacluster":
            entry.update(voc_counts(root))
        if name == "witvix":
            entry.update(coco_text_counts(root))
        if name == "bapatla":
            entry.update(bapatla_text_counts(root, images, copied))
            entry["by_series"] = bapatla_series(images, copied)
        report["datasets"][name] = entry
        print(name, json.dumps(entry))
    out = REPO_ROOT / "results" / "candidate_audit.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
