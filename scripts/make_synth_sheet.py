"""Draw 50 synthetic plates for review. Left: the degraded crop. Right: what the
CRNN sees after preprocessing.

Usage: python scripts/make_synth_sheet.py [--out results/ocr_synthetic_samples.jpg]
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from anpr.config import REPO_ROOT, load_config
from anpr.ocr.data import font_paths, saisirishan_texts
from anpr.ocr.preprocess import prepare, to_input
from anpr.ocr.synth import synthesise
from anpr.ocr.text import sample_parts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    default = REPO_ROOT / "results" / "ocr_synthetic_samples.jpg"
    parser.add_argument("--out", type=Path, default=default)
    args = parser.parse_args()
    config = load_config("configs/ocr.yaml")
    shape, synth = config["input"], config["synth"]
    forbidden = saisirishan_texts(REPO_ROOT / load_config()["raw_dir"])
    fonts = font_paths(config)
    cell_width, cell_height, columns = 470, 110, 2
    sheet = Image.new("RGB", (cell_width * columns, cell_height * 25), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    for i in range(50):
        parts = sample_parts(config["seed"], i, forbidden, synth["bharat_share"])
        image, info = synthesise(config["seed"], i, parts, fonts, synth)
        x, y = (i % columns) * cell_width, (i // columns) * cell_height
        shown = Image.fromarray(image)
        shown.thumbnail((240, 80))
        sheet.paste(shown, (x + 5, y + 5))
        gray = prepare(image, {"two_line_aspect": shape["two_line_aspect"]})
        seen = to_input(gray, shape["height"], shape["width"])
        sheet.paste(Image.fromarray(((seen + 1) * 127.5).astype(np.uint8)), (x + 260, y + 25))
        layout = "two-line" if info["two_line"] else "one-line"
        draw.text((x + 5, y + 90), f"{i:02d} {info['text']}  {info['colour']}  {layout}", (0, 0, 0))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.out, quality=88)
    print(args.out)


if __name__ == "__main__":
    main()
