"""Hand-check plate text labels: see each crop, accept the label or correct it.

A local desktop window. It opens no network connection. Progress is saved after
every answer to data/labels/label_checks.csv (not committed: it holds plate
numbers), so you can close it and resume.

Keys: Enter = save what is in the box, Ctrl+U = unreadable, Ctrl+B = bad box,
PageUp = previous, PageDown = skip.

Usage:
  python scripts/check_labels.py              check val and test
  python scripts/check_labels.py --summary    write counts to results/
"""

import argparse
import json
import tkinter as tk
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageTk

from anpr.config import REPO_ROOT
from anpr.data.index import load_rgb
from anpr.data.label_check import judge, load_checks, save_checks, summarise

CROP_SIZE = (900, 220)
CONTEXT_SIZE = (900, 340)


def fit(image: Image.Image, size: tuple[int, int]) -> Image.Image:
    """Scale up or down to fill `size` while keeping the aspect ratio."""
    scale = min(size[0] / image.width, size[1] / image.height)
    new = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
    return image.resize(new, Image.Resampling.LANCZOS)


class Checker:
    def __init__(self, root: tk.Tk, rows: pd.DataFrame, images: Path, out: Path) -> None:
        self.root, self.rows, self.images, self.out = root, rows, images, out
        self.checks = load_checks(out)
        unchecked = (i for i, md5 in enumerate(rows["md5"]) if md5 not in self.checks)
        self.position = next(unchecked, 0)

        root.title("Plate label check")
        self.status = tk.Label(root, font=("Segoe UI", 11))
        self.crop = tk.Label(root)
        self.entry = tk.Entry(root, font=("Consolas", 28), justify="center", width=16)
        buttons = tk.Frame(root)
        for text, command in [
            ("Previous (PgUp)", lambda: self.move(-1)),
            ("Save (Enter)", self.answer),
            ("Unreadable (Ctrl+U)", lambda: self.answer("unreadable")),
            ("Bad box (Ctrl+B)", lambda: self.answer("bad_box")),
            ("Skip (PgDn)", lambda: self.move(1)),
        ]:
            tk.Button(buttons, text=text, command=command).pack(side="left", padx=4)
        self.context = tk.Label(root)
        for widget in (self.status, self.crop, self.entry, buttons, self.context):
            widget.pack(padx=10, pady=5)

        for key, action in [
            ("<Return>", lambda: self.answer()),
            ("<Control-u>", lambda: self.answer("unreadable")),
            ("<Control-b>", lambda: self.answer("bad_box")),
            ("<Prior>", lambda: self.move(-1)),
            ("<Next>", lambda: self.move(1)),
        ]:
            # "break" stops the Entry widget from also handling the key.
            self.entry.bind(key, lambda _event, run=action: (run(), "break")[1])
        self.show()

    def show(self, message: str = "") -> None:
        row = self.rows.iloc[self.position]
        image = load_rgb(self.images / row["path"])
        box = (row["xmin"], row["ymin"], row["xmax"], row["ymax"])
        margin = 0.08 * (box[2] - box[0])
        crop = image.crop(
            (
                max(0, box[0] - margin),
                max(0, box[1] - margin),
                min(image.width, box[2] + margin),
                min(image.height, box[3] + margin),
            )
        )
        ImageDraw.Draw(image).rectangle(box, outline="red", width=max(2, image.width // 200))
        self.crop_photo = ImageTk.PhotoImage(fit(crop, CROP_SIZE))
        self.context_photo = ImageTk.PhotoImage(fit(image, CONTEXT_SIZE))
        self.crop.config(image=self.crop_photo)
        self.context.config(image=self.context_photo)

        previous = self.checks.get(row["md5"])
        self.entry.delete(0, "end")
        self.entry.insert(0, previous.text if previous else row["text"])
        self.entry.focus_set()
        done = sum(md5 in self.checks for md5 in self.rows["md5"])
        state = f"saved as {previous.verdict}" if previous else "not checked"
        self.status.config(
            text=f"{self.position + 1}/{len(self.rows)}  ({done} checked)  "
            f"{row['split']}, {row['source']}  |  {state}  {message}"
        )

    def move(self, step: int) -> None:
        self.position = min(max(self.position + step, 0), len(self.rows) - 1)
        self.show()

    def answer(self, flag: str | None = None) -> None:
        row = self.rows.iloc[self.position]
        try:
            check = judge(row["text"], self.entry.get(), flag)
        except ValueError as error:
            self.show(str(error))
            return
        self.checks[row["md5"]] = check
        save_checks(self.out, self.checks)
        if all(md5 in self.checks for md5 in self.rows["md5"]):
            self.show("ALL CHECKED")
        else:
            self.move(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", default="data/processed/index.csv")
    parser.add_argument("--images", default="data/raw/saisirishan")
    parser.add_argument("--out", default="data/labels/label_checks.csv")
    parser.add_argument("--splits", nargs="+", default=["val", "test"])
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    index = pd.read_csv(REPO_ROOT / args.index, keep_default_na=False)
    out = REPO_ROOT / args.out
    if args.summary:
        summary = summarise(index, load_checks(out), args.splits)
        target = REPO_ROOT / "results" / "label_check_summary.json"
        target.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(summary, indent=2))
        return
    rows = index[index["split"].isin(args.splits)].sort_values(["split", "md5"])
    root = tk.Tk()
    Checker(root, rows.reset_index(drop=True), REPO_ROOT / args.images, out)
    root.mainloop()


if __name__ == "__main__":
    main()
