"""Training samples: synthetic plates generated on the fly, optionally mixed with
Witvix crops. Also the labelled crops used for evaluation."""

import random
from pathlib import Path

import numpy as np
import pandas as pd

from anpr.config import REPO_ROOT, load_config
from anpr.data.annotations import parse_voc
from anpr.data.hashing import md5_file
from anpr.data.index import load_rgb, pair_files
from anpr.data.pool import witvix
from anpr.ocr.preprocess import prepare, to_input
from anpr.ocr.synth import synthesise
from anpr.ocr.text import sample_parts
from anpr.plates import normalise_plate

SYNTH_VAL_OFFSET = 10**9  # sample indices that training never reaches


def font_paths(config: dict) -> list[Path]:
    paths = [REPO_ROOT / config["fonts_dir"] / font["file"] for font in config["fonts"]]
    missing = [p.name for p in paths if not p.exists()]
    if missing:
        raise SystemExit(f"fonts missing, run scripts/download_fonts.py: {missing}")
    return paths


def saisirishan_texts(raw: Path) -> set[str]:
    """Every plate text of the evaluation dataset. None of them may be generated."""
    pairs, _, _ = pair_files(raw / load_config()["datasets"]["saisirishan"]["dir"])
    texts = {normalise_plate(text) for _, xml in pairs for text, _ in parse_voc(xml).objects}
    texts.discard("")
    if not texts:
        raise SystemExit("no saisirishan labels found; download the dataset first")
    return texts


def crop(image: np.ndarray, box: list[float]) -> np.ndarray:
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    return image[max(y1, 0) : max(y2, 0), max(x1, 0) : max(x2, 0)]


def witvix_crops(raw: Path, forbidden: set[str]) -> list[tuple[np.ndarray, str]]:
    """RGB crops of the Witvix images that splits/pool.csv assigns to OCR training."""
    pool = pd.read_csv(REPO_ROOT / "splits" / "pool.csv", keep_default_na=False)
    wanted = set(pool.loc[pool["role"] == "ocr_train", "md5"])
    crops, found = [], 0
    for record in witvix(raw, load_config()):
        path = raw / record["path"]
        if md5_file(path) not in wanted:
            continue
        found += 1
        image = np.asarray(load_rgb(path))
        for box, text in zip(record["boxes"], record["texts"], strict=True):
            piece = crop(image, box)
            if text and text not in forbidden and min(piece.shape[:2]) >= 8:
                crops.append((piece.copy(), text))
    if found != len(wanted):
        raise SystemExit(f"witvix: {found} of {len(wanted)} listed images found")
    return crops


def augment_real(rng: random.Random, image: np.ndarray) -> np.ndarray:
    """Mild jitter of a real crop: shift the box edges, change the lighting."""
    height, width = image.shape[:2]
    left, right = (int(rng.uniform(0, 0.03) * width) for _ in range(2))
    top, bottom = (int(rng.uniform(0, 0.05) * height) for _ in range(2))
    piece = image[top : height - bottom, left : width - right].astype(np.float32)
    piece = piece * rng.uniform(0.7, 1.25) + rng.uniform(-25, 25)
    return np.clip(piece, 0, 255).astype(np.uint8)


class PlateDataset:
    """Item `i` is (input image, text). The same `i` always gives the same item."""

    def __init__(
        self,
        config: dict,
        forbidden: set[str],
        indices: range,
        real: list[tuple[np.ndarray, str]] | None = None,
    ) -> None:
        self.config, self.forbidden, self.indices = config, forbidden, indices
        self.fonts = font_paths(config)
        self.real = real or []

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> tuple[np.ndarray, str]:
        seed, index = self.config["seed"], self.indices[item]
        rng = random.Random(f"{seed}:{index}:mix")
        if self.real and rng.random() < self.config["train"]["real_fraction"]:
            image, text = self.real[rng.randrange(len(self.real))]
            image = augment_real(rng, image)
        else:
            synth = self.config["synth"]
            parts = sample_parts(seed, index, self.forbidden, synth["bharat_share"])
            image, info = synthesise(seed, index, parts, self.fonts, synth)
            text = info["text"]
        shape = self.config["input"]
        gray = prepare(image, {"two_line_aspect": shape["two_line_aspect"]})
        return to_input(gray, shape["height"], shape["width"]), text


def eval_rows(part: str) -> list[dict]:
    """md5, path, box, text and group of every readable plate in `val` or `ocr_test`.

    Uses the hand-checked text, so run scripts/apply_label_checks.py first.
    """
    processed = REPO_ROOT / "data" / "processed"
    labels = pd.read_csv(processed / "ocr_labels.csv", keep_default_na=False, dtype={"text": str})
    labels = labels[(labels["part"] == part) & (labels["text"] != "")]
    index = pd.read_csv(processed / "index.csv", keep_default_na=False).set_index("md5")
    raw = REPO_ROOT / load_config()["raw_dir"]
    base = raw / load_config()["datasets"]["saisirishan"]["dir"]
    rows = []
    for row in labels.itertuples():
        entry = index.loc[row.md5]
        rows.append(
            {
                "md5": row.md5,
                "path": base / entry.path,
                "box": [float(entry[k]) for k in ("xmin", "ymin", "xmax", "ymax")],
                "text": row.text,
                "group": int(entry.group),
            }
        )
    return rows
