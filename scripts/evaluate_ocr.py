"""Compare OCR engines, preprocessing variants and format correction.

On val every variant of configs/ocr.yaml is run and the best one is recorded. On
the test set only that recorded setting is run, once. Predictions are cached in
data/processed/ocr_cache (they hold plate numbers), so an interrupted run resumes.
Only counts and scores are written to results/.

Usage:
  python scripts/evaluate_ocr.py --engine tesseract
  python scripts/evaluate_ocr.py --engine easyocr
  python scripts/evaluate_ocr.py --engine crnn --name crnn_synth --weights weights/crnn_synth.pt
  ... --part ocr_test --confirm-test      (final reporting only)
"""

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np

from anpr.config import REPO_ROOT, load_config
from anpr.data.hashing import md5_file
from anpr.data.index import load_rgb
from anpr.ocr import engines
from anpr.ocr.data import crop, eval_rows
from anpr.ocr.preprocess import prepare
from anpr.ocr.scoring import confusions, score
from anpr.ocr.select import best_setting, variant_settings
from anpr.ocr.text import correct_format


def make_reader(engine: str, options: dict, weights: Path | None, shape: dict) -> engines.Reader:
    if engine == "tesseract":
        return engines.tesseract(options)
    if engine == "easyocr":
        return engines.easyocr(options)
    return engines.crnn(options, weights, shape["height"], shape["width"])


def predict(engine: str, settings: dict, weights: Path | None, rows: list, cache: Path) -> dict:
    """{md5: [text, milliseconds]} for one variant, from the cache if complete."""
    shape = load_config("configs/ocr.yaml")["input"]
    key = json.dumps([settings, md5_file(weights) if weights else "", [r["md5"] for r in rows]])
    path = cache / f"{hashlib.sha1(key.encode()).hexdigest()[:12]}.json"
    done = json.loads(path.read_text()) if path.exists() else {}
    todo = [r for r in rows if r["md5"] not in done]
    if not todo:
        return done
    reader = make_reader(engine, settings, weights, shape)
    reader(np.full((40, 160), 255, np.uint8))  # load lazily built parts before timing
    for count, row in enumerate(todo, 1):
        image = crop(np.asarray(load_rgb(row["path"])), row["box"])
        start = time.perf_counter()
        text = reader(prepare(image, settings))
        done[row["md5"]] = [text, 1000 * (time.perf_counter() - start)]
        if count % 25 == 0 or count == len(todo):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(done))
            print(f"  {count}/{len(todo)}", flush=True)
    return done


def evaluate(rows: list, predictions: dict, correction: bool, config: dict) -> dict:
    truths = [r["text"] for r in rows]
    texts = [predictions[r["md5"]][0] for r in rows]
    if correction:
        texts = [correct_format(t) for t in texts]
    times = [predictions[r["md5"]][1] for r in rows]
    return {
        **score(
            truths,
            texts,
            [r["group"] for r in rows],
            config["bootstrap_samples"],
            config["confidence"],
        ),
        "confusions": confusions(truths, texts),
        "latency_ms": {
            "p50": float(np.percentile(times, 50)),
            "p95": float(np.percentile(times, 95)),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", required=True, choices=["tesseract", "easyocr", "crnn"])
    parser.add_argument("--name", help="result name, default the engine")
    parser.add_argument("--weights", type=Path, help="CRNN weights")
    parser.add_argument("--part", default="val", choices=["val", "ocr_test"])
    parser.add_argument("--confirm-test", action="store_true")
    args = parser.parse_args()
    if args.engine == "crnn" and not args.weights:
        parser.error("crnn needs --weights")
    name = args.name or args.engine
    results = REPO_ROOT / "results"
    out = results / f"ocr_{args.part}_{name}.json"
    config = load_config("configs/ocr.yaml")["evaluate"]
    settings = variant_settings(config, args.engine)
    corrections = [False, True]

    if args.part == "ocr_test":
        chosen_file = results / f"ocr_val_{name}.json"
        if not args.confirm_test:
            parser.error("the test set is for final reporting only: add --confirm-test")
        if out.exists():
            parser.error(f"{out.name} exists: the test set has already been run")
        if not chosen_file.exists():
            parser.error("choose the setting on val first")
        saved = json.loads(chosen_file.read_text())
        if args.weights and saved["weights_md5"] != md5_file(args.weights):
            parser.error("these are not the weights the val setting was chosen with")
        chosen = saved["selected"]
        settings = {chosen["variant"]: saved["settings"][chosen["variant"]]}
        corrections = [chosen["correction"]]

    cv2.setNumThreads(1)
    rows = eval_rows(args.part)
    cache = REPO_ROOT / "data" / "processed" / "ocr_cache" / args.part / name
    data = load_config()["evaluation"]
    runs = []
    for variant, values in settings.items():
        print(f"{name} {variant}", flush=True)
        predictions = predict(args.engine, values, args.weights, rows, cache)
        for correction in corrections:
            scored = evaluate(rows, predictions, correction, data)
            runs.append({"variant": variant, "correction": correction, **scored})

    summary = {
        "engine": args.engine,
        "part": args.part,
        "plates": len(rows),
        "groups": len({r["group"] for r in rows}),
        "weights_md5": md5_file(args.weights) if args.weights else None,
        "settings": settings,
        "selected": best_setting(runs),
        "runs": runs,
    }
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with out.with_suffix(".csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        columns = [
            "variant",
            "correction",
            "exact",
            "exact_low",
            "exact_high",
            "cer",
            "cer_low",
            "cer_high",
            "p50_ms",
            "p95_ms",
        ]
        writer.writerow(columns)
        for run in runs:
            exact, cer, latency = run["exact_match"], run["cer"], run["latency_ms"]
            writer.writerow(
                [
                    run["variant"],
                    run["correction"],
                    exact["value"],
                    exact["low"],
                    exact["high"],
                    cer["value"],
                    cer["low"],
                    cer["high"],
                    latency["p50"],
                    latency["p95"],
                ]
            )
            print(
                f"{run['variant']:14s} correction={run['correction']!s:5s} "
                f"exact {exact['value']:.3f} cer {cer['value']:.3f} "
                f"p50 {latency['p50']:.0f} ms"
            )
    print("selected:", summary["selected"])


if __name__ == "__main__":
    main()
