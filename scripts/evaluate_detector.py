"""Final local evaluation of the selected deep detector. Run once.

The ONNX file runs through the app's own preprocessing and decoding, so the
numbers describe what is deployed. The confidence threshold is chosen on
saisirishan val (best F1, as in Phase 1), then applied unchanged to the other
sets. Detections are saved as they are made, so a stopped run resumes. Refuses to
run again once results exist. --val-only stops before any test image is read.

Usage: python scripts/evaluate_detector.py --weights weights/detector.onnx [--val-only]
"""

import argparse
import json
from hashlib import md5
from pathlib import Path

import numpy as np

from anpr.config import REPO_ROOT, load_config
from anpr.data.detection_sets import Item, load_sets
from anpr.data.index import load_rgb
from anpr.metrics import average_precision, group_bootstrap, match_counts
from anpr.serve.models import YoloDetector

EVAL = load_config()["evaluation"]
OUT = REPO_ROOT / "results" / "yolo_detection.json"
VAL_OUT = REPO_ROOT / "results" / "detector" / "val_threshold.json"
SETS = ["val", "val_tkm", "test", "test_one_camera"]
MIN_CONF, MAX_DET = 0.01, 20  # enough for AP, small enough to keep


def detections(model: YoloDetector, items: list[Item], cache: Path) -> list:
    done = cache.read_text().splitlines() if cache.exists() else []
    with cache.open("a", buffering=1) as handle:
        for item in items[len(done) :]:
            boxes, scores = model(np.asarray(load_rgb(item.path)))
            row = json.dumps([boxes[:MAX_DET].tolist(), scores[:MAX_DET].tolist()])
            handle.write(row + "\n")
            done.append(row)
    return [
        (np.array(boxes, dtype=float).reshape(-1, 4), np.array(scores, dtype=float))
        for boxes, scores in map(json.loads, done)
    ]


def counts(items: list[Item], found: list, threshold: float) -> np.ndarray:
    rows = []
    for item, (boxes, scores) in zip(items, found, strict=True):
        keep = scores >= threshold
        tp, fp, fn = match_counts(item.boxes, boxes[keep], scores[keep], EVAL["iou_threshold"])
        rows.append((tp, fp, fn, int(tp > 0)))
    return np.array(rows, dtype=float)


def best_threshold(items: list[Item], found: list) -> float:
    def f1(threshold: float) -> float:
        tp, fp, fn, _ = counts(items, found, threshold).sum(axis=0)
        return 2 * tp / (2 * tp + fp + fn) if tp else 0.0

    return max((round(float(t), 2) for t in np.arange(0.05, 0.96, 0.05)), key=f1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True, help="the exported .onnx")
    parser.add_argument("--val-only", action="store_true")
    args = parser.parse_args()
    if OUT.exists():
        raise SystemExit(f"{OUT} exists: the test sets have already been used")
    nms_iou = load_config("configs/app.yaml")["detector"]["nms_iou"]
    model = YoloDetector(args.weights, {"confidence": MIN_CONF, "nms_iou": nms_iou})
    weights = args.weights.read_bytes()
    digest = md5(weights + f"onnx {nms_iou}".encode()).hexdigest()[:10]
    cache = REPO_ROOT / "data" / "processed" / "yolo_cache" / digest
    cache.mkdir(parents=True, exist_ok=True)

    sets = load_sets()
    threshold = None
    report = {
        "runtime": "onnxruntime, the app's preprocessing and decoding",
        "onnx_md5": md5(weights).hexdigest(),
        "imgsz": model.size,
        "nms_iou": nms_iou,
        "iou_threshold": EVAL["iou_threshold"],
        "results": {},
    }
    for name in SETS[:1] if args.val_only else SETS:  # val comes first and fixes the threshold
        items = sets[name]
        found = detections(model, items, cache / f"{name}.jsonl")
        if threshold is None:
            threshold = best_threshold(items, found)
            report["confidence_threshold"] = threshold
        groups = [item.group for item in items]
        boot = (EVAL["bootstrap_samples"], EVAL["confidence"], load_config()["seed"])
        report["results"][name] = {
            "images": len(items),
            "boxes": int(sum(len(i.boxes) for i in items)),
            "groups": len(set(groups)),
            "metrics": group_bootstrap(counts(items, found, threshold), groups, *boot)
            | average_precision([i.boxes for i in items], found, groups, *boot),
        }
        print(name, "done", flush=True)
    target = VAL_OUT if args.val_only else OUT
    target.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(target.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
