"""Minimal .xlsx reader for the one spreadsheet we need."""

import re
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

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
