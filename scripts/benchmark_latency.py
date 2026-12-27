"""CPU latency of one detector, the same way for every detector.

Method: the saisirishan val images, one CPU thread, warm-up, then several passes;
each image's time is the median over passes. File decoding is not timed; all
preprocessing, inference and non-maximum suppression are. Refuses to start when
free memory is low, because swapping inflates the times.

Usage:
  python scripts/benchmark_latency.py classical
  python scripts/benchmark_latency.py yolo --weights weights/detector.pt --imgsz 640 --conf 0.25
"""

import argparse
import json
import platform
import time
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
import psutil
from threadpoolctl import threadpool_limits

from anpr.config import REPO_ROOT
from anpr.data.detection_sets import load_sets
from anpr.data.index import load_rgb

OUT = REPO_ROOT / "results" / "latency.json"


def classical_detector() -> Callable[[np.ndarray], object]:
    from run_classical import final_detectors

    model = final_detectors()["with_svm"]
    return lambda bgr: model.detect(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))


def yolo_detector(weights: Path, imgsz: int, conf: float) -> Callable[[np.ndarray], object]:
    import torch
    import ultralytics

    torch.set_num_threads(1)
    ultralytics.settings.update({"sync": False})
    model = ultralytics.YOLO(weights, task="detect")
    return lambda bgr: model.predict(bgr, imgsz=imgsz, conf=conf, device="cpu", verbose=False)


def free_gb() -> float:
    return psutil.virtual_memory().available / 2**30


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=["classical", "yolo"])
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--passes", type=int, default=3)
    parser.add_argument("--min-free-gb", type=float, default=1.5)
    args = parser.parse_args()
    if free_gb() < args.min_free_gb:
        raise SystemExit(
            f"only {free_gb():.2f} GB free, need {args.min_free_gb}. Close other programs."
        )

    cv2.setNumThreads(1)
    threadpool_limits(1)
    if args.method == "yolo":
        detect = yolo_detector(args.weights, args.imgsz, args.conf)
        key = f"yolo:{args.weights.name}:{args.imgsz}"
    else:
        detect, key = classical_detector(), "classical_hog_svm"

    paths = [item.path for item in load_sets()["val"]]
    start_free, lowest_free = free_gb(), free_gb()
    for path in paths[:5]:
        detect(np.ascontiguousarray(np.asarray(load_rgb(path))[..., ::-1]))
    times = np.zeros((args.passes, len(paths)))
    for p in range(args.passes):
        for i, path in enumerate(paths):
            bgr = np.ascontiguousarray(np.asarray(load_rgb(path))[..., ::-1])
            start = time.perf_counter()
            detect(bgr)
            times[p, i] = 1000 * (time.perf_counter() - start)
        lowest_free = min(lowest_free, free_gb())
        print(f"pass {p + 1}: median {np.median(times[p]):.1f} ms", flush=True)

    per_image = np.median(times, axis=0)
    report = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    report[key] = {
        "images": len(paths),
        "passes": args.passes,
        "threads": 1,
        "processor": platform.processor(),
        "free_memory_gb": {"at_start": round(start_free, 2), "lowest": round(lowest_free, 2)},
        "ms_per_image": {
            "mean": float(per_image.mean()),
            "p50": float(np.percentile(per_image, 50)),
            "p95": float(np.percentile(per_image, 95)),
        },
        "pass_medians_ms": [float(v) for v in np.median(times, axis=1)],
    }
    OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report[key], indent=2))


if __name__ == "__main__":
    main()
