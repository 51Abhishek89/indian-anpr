"""Audit both candidate datasets and save counts to results/dataset_audit.json.

The output holds counts only: no plate text, file names or image data.

Usage: python scripts/audit_datasets.py
"""

import json
from collections import Counter
from pathlib import Path

from PIL import Image

from anpr.config import REPO_ROOT, load_config
from anpr.data.annotations import parse_voc, parse_yolo
from anpr.data.hashing import md5_file
from anpr.data.index import IMAGE_SUFFIXES, load_rgb, pair_files
from anpr.plates import is_indian_format, normalise_plate


def _images(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)


def audit_voc(root: Path) -> dict:
    pairs, orphan_xml, orphan_images = pair_files(root)
    images = _images(root)
    hashes = {p: md5_file(p) for p in images}
    texts, boxes_per_file, invalid, size_mismatch = [], Counter(), 0, 0
    labels_by_hash: dict[str, set] = {}
    for image_path, xml_path in pairs:
        annotation = parse_voc(xml_path)
        boxes_per_file[len(annotation.objects)] += 1
        width, height = load_rgb(image_path).size
        size_mismatch += (annotation.width, annotation.height) != (width, height)
        for text, box in annotation.objects:
            texts.append(normalise_plate(text))
            invalid += not box.is_valid(width, height)
            labels_by_hash.setdefault(hashes[image_path], set()).add((normalise_plate(text), box))
    plate_counts = Counter(t for t in texts if is_indian_format(t))
    group_sizes = Counter(hashes.values())
    return {
        "images": len(images),
        "unique_images_by_md5": len(group_sizes),
        "exact_duplicate_groups": sum(n > 1 for n in group_sizes.values()),
        "duplicate_groups_with_different_text": sum(
            len({t for t, _ in v}) > 1 for v in labels_by_hash.values()
        ),
        "duplicate_groups_with_different_box": sum(
            len({b for _, b in v}) > 1 for v in labels_by_hash.values()
        ),
        "images_without_label": len(orphan_images),
        "labels_without_image": len(orphan_xml),
        "boxes": len(texts),
        "boxes_per_file": dict(sorted(boxes_per_file.items())),
        "invalid_boxes": invalid,
        "xml_size_mismatches": size_mismatch,
        "has_plate_text": True,
        "text_matches_indian_format": sum(map(is_indian_format, texts)),
        "unique_valid_plates": len(plate_counts),
        "valid_plates_seen_more_than_once": sum(n > 1 for n in plate_counts.values()),
    }


def audit_yolo(root: Path) -> dict:
    images = _images(root)
    labels = {p.stem: p for p in (root / "labels").glob("*.txt")}
    group_sizes = Counter(md5_file(p) for p in images)
    boxes_per_file, invalid, total = Counter(), 0, 0
    for path in images:
        if path.stem not in labels:
            continue
        with Image.open(path) as image:
            width, height = image.size
        boxes = parse_yolo(labels[path.stem], width, height)
        boxes_per_file[len(boxes)] += 1
        total += len(boxes)
        # One pixel of tolerance for rounding in the relative coordinates.
        invalid += sum(
            not (-1 <= b.xmin < b.xmax <= width + 1 and -1 <= b.ymin < b.ymax <= height + 1)
            for b in boxes
        )
    return {
        "images": len(images),
        "unique_images_by_md5": len(group_sizes),
        "exact_duplicate_groups": sum(n > 1 for n in group_sizes.values()),
        "images_without_label": sum(p.stem not in labels for p in images),
        "boxes": total,
        "boxes_per_file": dict(sorted(boxes_per_file.items())),
        "invalid_boxes": invalid,
        "has_plate_text": False,
    }


def main() -> None:
    config = load_config()
    raw = REPO_ROOT / config["raw_dir"]
    report = {
        "saisirishan": audit_voc(raw / "saisirishan"),
        "kedarsai": audit_yolo(raw / "kedarsai"),
    }
    out = REPO_ROOT / config["results_dir"] / "dataset_audit.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
