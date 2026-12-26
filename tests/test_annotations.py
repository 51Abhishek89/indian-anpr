from pathlib import Path

from anpr.data.annotations import Box, parse_voc, parse_yolo

VOC = """<annotation><size><width>100</width><height>50</height></size>
<object><name>XX09YZ0000</name>
<bndbox><xmin>10</xmin><ymin>5</ymin><xmax>60</xmax><ymax>25</ymax></bndbox>
</object></annotation>"""


def test_parse_voc(tmp_path: Path) -> None:
    path = tmp_path / "a.xml"
    path.write_text(VOC, encoding="utf-8")
    annotation = parse_voc(path)
    assert (annotation.width, annotation.height) == (100, 50)
    assert annotation.objects == (("XX09YZ0000", Box(10, 5, 60, 25)),)


def test_parse_yolo_converts_to_pixels(tmp_path: Path) -> None:
    path = tmp_path / "a.txt"
    path.write_text("0 0.5 0.5 0.2 0.4\n\n", encoding="utf-8")
    [box] = parse_yolo(path, 100, 50)
    assert (box.xmin, box.ymin, box.xmax, box.ymax) == (40, 15, 60, 35)


def test_box_validity() -> None:
    assert Box(0, 0, 10, 10).is_valid(10, 10)
    assert not Box(0, 0, 11, 10).is_valid(10, 10)
    assert not Box(5, 5, 5, 10).is_valid(10, 10)
