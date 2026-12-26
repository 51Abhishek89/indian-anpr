"""Build a table of the primary (saisirishan) dataset from the raw files."""

import re
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from anpr.data.annotations import parse_voc
from anpr.data.hashing import md5_file, phash
from anpr.plates import is_indian_format, normalise_plate

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
_SOURCES = {"State-wise_OLX": "olx", "google_images": "google", "video_images": "video"}
_VIDEO = re.compile(r"^(video\d+)_\d+", re.IGNORECASE)


def video_id(filename: str) -> str:
    """`video10_110.jpg` -> `video10`. Empty string if not a video frame."""
    match = _VIDEO.match(filename)
    return match.group(1).lower() if match else ""


def pair_files(root: Path) -> tuple[list[tuple[Path, Path]], list[Path], list[Path]]:
    """Match each XML with the image of the same stem in the same folder.

    Returns (pairs, XML files without an image, images without an XML).
    """
    images: dict[tuple[Path, str], list[Path]] = {}
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() in IMAGE_SUFFIXES:
            images.setdefault((path.parent, path.stem), []).append(path)
    pairs, orphan_xml, used = [], [], set()
    for xml in sorted(root.rglob("*.xml")):
        candidates = images.get((xml.parent, xml.stem))
        if not candidates:
            orphan_xml.append(xml)
            continue
        pairs.append((candidates[0], xml))
        used.add(candidates[0])
    orphan_images = [p for group in images.values() for p in group if p not in used]
    return pairs, orphan_xml, orphan_images


def load_rgb(path: Path) -> Image.Image:
    """Open an image with its EXIF orientation applied."""
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def build_index(root: Path) -> pd.DataFrame:
    """One row per labelled image file, duplicates included.

    The primary dataset has exactly one box per XML; a different count raises.
    """
    rows = []
    pairs, _, _ = pair_files(root)
    for image_path, xml_path in pairs:
        annotation = parse_voc(xml_path)
        if len(annotation.objects) != 1:
            raise ValueError(f"{xml_path}: expected 1 box, found {len(annotation.objects)}")
        text_raw, box = annotation.objects[0]
        image = load_rgb(image_path)
        width, height = image.size
        relative = image_path.relative_to(root)
        rows.append(
            {
                "md5": md5_file(image_path),
                "path": relative.as_posix(),
                "source": _SOURCES[relative.parts[0]],
                "video": video_id(image_path.name),
                "width": width,
                "height": height,
                "xml_size_matches": (annotation.width, annotation.height) == (width, height),
                "xmin": box.xmin,
                "ymin": box.ymin,
                "xmax": box.xmax,
                "ymax": box.ymax,
                "box_valid": box.is_valid(width, height),
                "text": normalise_plate(text_raw),
                "text_valid": is_indian_format(text_raw),
                "phash": phash(np.asarray(image.convert("L"))),
            }
        )
    return pd.DataFrame(rows)
