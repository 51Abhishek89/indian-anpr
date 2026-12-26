"""Parsers for Pascal VOC (XML) and YOLO (txt) box labels."""

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Box:
    """Axis-aligned box in pixels."""

    xmin: float
    ymin: float
    xmax: float
    ymax: float

    @property
    def width(self) -> float:
        return self.xmax - self.xmin

    @property
    def height(self) -> float:
        return self.ymax - self.ymin

    def is_valid(self, image_width: int, image_height: int) -> bool:
        """Positive area and fully inside the image."""
        return (
            0 <= self.xmin < self.xmax <= image_width and 0 <= self.ymin < self.ymax <= image_height
        )


@dataclass(frozen=True)
class VocAnnotation:
    """Contents of one VOC file. `width` and `height` are as declared in the XML."""

    width: int
    height: int
    objects: tuple[tuple[str, Box], ...]


def parse_voc(path: Path) -> VocAnnotation:
    root = ET.parse(path).getroot()
    objects = []
    for obj in root.findall("object"):
        bnd = obj.find("bndbox")
        if bnd is None:
            continue
        box = Box(*(float(bnd.findtext(k, "0")) for k in ("xmin", "ymin", "xmax", "ymax")))
        objects.append(((obj.findtext("name") or "").strip(), box))
    return VocAnnotation(
        width=int(float(root.findtext("size/width", "0"))),
        height=int(float(root.findtext("size/height", "0"))),
        objects=tuple(objects),
    )


def parse_yolo(path: Path, image_width: int, image_height: int) -> list[Box]:
    """YOLO lines are `class cx cy w h`, all relative to the image size."""
    boxes = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        cx, cy, w, h = (float(v) for v in parts[1:5])
        boxes.append(
            Box(
                (cx - w / 2) * image_width,
                (cy - h / 2) * image_height,
                (cx + w / 2) * image_width,
                (cy + h / 2) * image_height,
            )
        )
    return boxes
