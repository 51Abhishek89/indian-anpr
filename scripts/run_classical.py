"""Phase 1: the classical OpenCV detector.

Stages, in order:
  localiser  choose candidate generator settings by candidate recall on val
  train      build HOG samples from train, cross-validate the SVM
  threshold  choose score threshold and NMS on val; compare variants on val
  evaluate   final report on test sets (run once, after the other stages)
  gallery    20 failures on val, saved locally (they contain dataset images)

Usage: python scripts/run_classical.py {localiser,train,threshold,evaluate,gallery}
"""

import argparse
import concurrent.futures
import dataclasses
import json
import os
import platform
import random
import time
from collections import Counter
from hashlib import md5
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from anpr.config import REPO_ROOT, load_config
from anpr.data.detection_sets import Item, load_gray, load_sets
from anpr.detection.classical import ClassicalDetector, hog_features, make_hog
from anpr.detection.fast_svm import faster
from anpr.detection.localise import (
    Limits,
    Params,
    candidates,
    limits_from_boxes,
    shrink,
)
from anpr.metrics import detection_metrics, group_bootstrap, iou_matrix, match_counts

CFG = load_config("configs/classical.yaml")
EVAL = load_config("configs/data.yaml")["evaluation"]
RESULTS = REPO_ROOT / "results"
WEIGHTS = REPO_ROOT / "weights"
IOU = EVAL["iou_threshold"]
WORKERS = int(os.environ.get("ANPR_WORKERS", "6"))


def log_mlflow(name: str, params: dict, metrics: dict) -> None:
    os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
    import mlflow

    mlflow.set_tracking_uri((REPO_ROOT / "mlruns").as_uri())
    mlflow.set_experiment("phase1-classical")
    with mlflow.start_run(run_name=name):
        mlflow.log_params(params)
        mlflow.log_metrics({k: float(v) for k, v in metrics.items()})


def save_json(name: str, value: dict) -> None:
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / name).write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def read_json(name: str) -> dict:
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def parallel(function, jobs: list) -> list:
    with concurrent.futures.ProcessPoolExecutor(WORKERS) as pool:
        return list(pool.map(function, jobs, chunksize=4))


def chosen() -> tuple[Limits, Params]:
    data = read_json("classical_localiser.json")
    limits = data["limits"]
    return (
        Limits(tuple(limits["aspect"]), tuple(limits["area"]), limits["min_height"]),
        Params(**data["chosen"]),
    )


def detector(svm=None, **settings) -> ClassicalDetector:
    limits, params = chosen()
    return ClassicalDetector(
        limits,
        settings.pop("params", params),
        CFG["work_max_side"],
        CFG["max_candidates"],
        tuple(CFG["hog"]["window"]),
        svm=svm,
        **settings,
    )


# ---------------------------------------------------------------- localiser


def _train_shape(item: Item) -> tuple[np.ndarray, np.ndarray]:
    with Image.open(item.path) as image:
        area = image.width * image.height
    return item.boxes, np.full(len(item.boxes), area, dtype=float)


def _recall_job(job: tuple) -> tuple[int, int, int]:
    item, limits, grid = job
    small, scale = shrink(load_gray(item.path), CFG["work_max_side"])
    result = []
    for params in grid:
        boxes, _ = candidates(small, limits, params, CFG["max_candidates"])
        overlaps = iou_matrix(item.boxes, boxes * scale)
        hit = int((overlaps.max(axis=1) >= IOU).sum()) if len(boxes) else 0
        result.append((hit, len(item.boxes), len(boxes)))
    return result


def stage_localiser() -> None:
    sets = load_sets()
    shapes = [_train_shape(item) for item in sets["train"]]
    boxes = np.vstack([s[0] for s in shapes])
    areas = np.concatenate([s[1] for s in shapes])
    limits = limits_from_boxes(boxes, areas, tuple(CFG["limit_quantiles"]))
    space = CFG["localiser_grid"]
    grid = [
        Params(method, bilateral, width)
        for method in space["methods"]
        for bilateral in space["bilateral"]
        for width in space["close_width"]
    ]
    per_image = np.array(parallel(_recall_job, [(i, limits, grid) for i in sets["val"]]))
    totals = per_image.sum(axis=0)
    table = pd.DataFrame(
        [
            {
                **dataclasses.asdict(params),
                "candidate_recall": hit / truth,
                "candidates_per_image": count / len(sets["val"]),
            }
            for params, (hit, truth, count) in zip(grid, totals, strict=True)
        ]
    )
    table.round(4).to_csv(RESULTS / "classical_localiser_val.csv", index=False)
    best = table.sort_values(
        ["candidate_recall", "candidates_per_image"], ascending=[False, True]
    ).index[0]
    save_json(
        "classical_localiser.json",
        {"limits": dataclasses.asdict(limits), "chosen": dataclasses.asdict(grid[best])},
    )
    print(table.to_string())
    print("chosen:", grid[best])


# ---------------------------------------------------------------- train


def _jitter(box: np.ndarray, rng: random.Random) -> np.ndarray:
    width, height = box[2] - box[0], box[3] - box[1]
    shift = np.array([rng.uniform(-0.05, 0.05) * width, rng.uniform(-0.08, 0.08) * height] * 2)
    grow = rng.uniform(-0.05, 0.08)
    return box + shift + np.array([-width, -height, width, height]) * grow / 2


def _sample_job(job: tuple) -> tuple[np.ndarray, np.ndarray]:
    """Positive and hard-negative HOG features from one training image."""
    number, item, limits, params = job
    rng = random.Random(CFG["seed"] * 100_003 + number)
    rules = CFG["samples"]
    small, scale = shrink(load_gray(item.path), CFG["work_max_side"])
    truth = item.boxes / scale
    hog = make_hog(tuple(CFG["hog"]["window"]))

    big = (truth[:, 2] - truth[:, 0] >= rules["min_plate_width"]) & (
        truth[:, 3] - truth[:, 1] >= rules["min_plate_height"]
    )
    positives = [box for box in truth[big]]
    positives += [_jitter(b, rng) for b in truth[big] for _ in range(rules["jitter_copies"])]

    boxes, _ = candidates(small, limits, params, CFG["max_candidates"])
    negatives = []
    if len(boxes):
        overlaps = iou_matrix(boxes, truth)
        worst = overlaps.max(axis=1) if len(truth) else np.zeros(len(boxes))
        pool = list(boxes[worst < rules["negative_max_iou"]])
        negatives = rng.sample(pool, min(len(pool), rules["hard_negatives_per_image"]))
    return (
        hog_features(small, np.array(positives).reshape(-1, 4), hog),
        hog_features(small, np.array(negatives).reshape(-1, 4), hog),
    )


def stage_train() -> None:
    limits, _ = chosen()
    items = load_sets()["train"]
    # One verifier for every generator variant, so negatives come from all of them.
    jobs = [(n, item, limits, Params("all", True, 17)) for n, item in enumerate(items)]
    samples = parallel(_sample_job, jobs)
    rng = np.random.default_rng(CFG["seed"])

    def stack(position: int, limit: int) -> tuple[np.ndarray, np.ndarray]:
        features = np.vstack([s[position] for s in samples])
        groups = np.concatenate(
            [np.full(len(s[position]), item.group) for s, item in zip(samples, items, strict=True)]
        )
        keep = rng.permutation(len(features))[:limit]
        return features[keep], groups[keep]

    positive, positive_groups = stack(0, CFG["samples"]["max_positives"])
    negative, negative_groups = stack(1, CFG["samples"]["max_negatives"])
    x = np.vstack([positive, negative])
    y = np.concatenate([np.ones(len(positive)), np.zeros(len(negative))])
    groups = np.concatenate([positive_groups, negative_groups])
    print(f"positives={len(positive)} negatives={len(negative)}", flush=True)

    grid = [
        {f"svm__{k}": v if isinstance(v, list) else [v] for k, v in g.items()}
        for g in CFG["svm"]["grid"]
    ]
    search = GridSearchCV(
        Pipeline([("scale", StandardScaler()), ("svm", SVC(cache_size=500))]),
        grid,
        scoring="average_precision",
        cv=GroupKFold(CFG["svm"]["cv_folds"]),
        n_jobs=WORKERS,
        verbose=2,
    )
    search.fit(x, y, groups=groups)
    table = pd.DataFrame(search.cv_results_)[["params", "mean_test_score", "std_test_score"]]
    table.to_csv(RESULTS / "classical_svm_cv.csv", index=False)
    WEIGHTS.mkdir(exist_ok=True)
    joblib.dump(search.best_estimator_, WEIGHTS / "hog_svm.joblib", compress=3)
    best = {k.removeprefix("svm__"): v for k, v in search.best_params_.items()}
    summary = {
        "positives": len(positive),
        "negatives": len(negative),
        "best_params": best,
        "cv_average_precision": float(search.best_score_),
        "support_vectors": int(search.best_estimator_["svm"].n_support_.sum()),
        "model_size_mb": round((WEIGHTS / "hog_svm.joblib").stat().st_size / 2**20, 2),
    }
    save_json("classical_svm.json", summary)
    log_mlflow("svm-cv", best, {"cv_average_precision": search.best_score_})
    print(json.dumps(summary, indent=2))


# ---------------------------------------------------------------- threshold


def _propose_job(job: tuple) -> tuple[np.ndarray, np.ndarray]:
    item, model = job
    return model.propose(load_gray(item.path))


def proposals(model: ClassicalDetector, items: list[Item]) -> list:
    return parallel(_propose_job, [(item, model) for item in items])


def count_rows(model: ClassicalDetector, items: list[Item], found: list) -> np.ndarray:
    """Per image: tp, fp, fn, hit."""
    rows = []
    for item, (boxes, scores) in zip(items, found, strict=True):
        kept, kept_scores = model.select(boxes, scores)
        tp, fp, fn = match_counts(item.boxes, kept, kept_scores, IOU)
        rows.append((tp, fp, fn, int(tp > 0)))
    return np.array(rows, dtype=float)


def summed(rows: np.ndarray) -> dict[str, float]:
    total = np.append(rows.sum(axis=0), len(rows))
    values = {k: float(v) for k, v in detection_metrics(total).items()}
    p, r = values["precision"], values["recall"]
    values["f1"] = 2 * p * r / (p + r) if p + r else 0.0
    return values


def tune(model: ClassicalDetector, items: list[Item]) -> tuple[ClassicalDetector, dict]:
    found = proposals(model, items)
    space = CFG["threshold_grid"]
    if model.svm is None:
        options = [
            {"top_k": k, "nms_iou": n} for k in space["baseline_top_k"] for n in space["nms_iou"]
        ]
    else:
        options = [
            {"score_threshold": s, "nms_iou": n} for s in space["score"] for n in space["nms_iou"]
        ]
    best = None
    for option in options:
        trial = dataclasses.replace(model, **option)
        score = summed(count_rows(trial, items, found))
        if best is None or score["f1"] > best[2]["f1"]:
            best = (trial, option, score)
    return best[0], {"settings": best[1], **best[2]}


def stage_threshold() -> None:
    items = load_sets()["val"]
    svm = joblib.load(WEIGHTS / "hog_svm.joblib")
    _, params = chosen()
    rows, final = [], {}
    for method in CFG["localiser_grid"]["methods"]:
        for name, model in [("localiser_only", None), ("with_svm", svm)]:
            variant = dataclasses.replace(params, method=method)
            _, result = tune(detector(model, params=variant), items)
            settings = result.pop("settings")
            rows.append({"method": method, "verifier": name, **result, **settings})
            log_mlflow(f"val-{method}-{name}", {"method": method, **settings}, result)
            if method == params.method:
                final[name] = settings
            print(rows[-1], flush=True)
    pd.DataFrame(rows).round(4).to_csv(RESULTS / "classical_variants_val.csv", index=False)
    save_json("classical_thresholds.json", final)


# ---------------------------------------------------------------- evaluate


def final_detectors() -> dict[str, ClassicalDetector]:
    settings = read_json("classical_thresholds.json")
    svm = faster(joblib.load(WEIGHTS / "hog_svm.joblib"))
    return {
        "localiser_only": detector(None, **settings["localiser_only"]),
        "with_svm": detector(svm, **settings["with_svm"]),
    }


def _timed_rows(
    model: ClassicalDetector, items: list[Item], cache: Path, deadline: float
) -> np.ndarray | None:
    """Per image: tp, fp, fn, hit, ms. Saved as it goes, so a stopped run resumes.

    Returns None if the time budget ran out first.
    """
    done = len(cache.read_text().splitlines()) if cache.exists() else 0
    with cache.open("a", buffering=1) as handle:
        for item in items[done:]:
            if time.monotonic() > deadline:
                return None
            gray = load_gray(item.path)
            start = time.perf_counter()
            boxes, scores = model.detect(gray)
            ms = 1000 * (time.perf_counter() - start)
            tp, fp, fn = match_counts(item.boxes, boxes, scores, IOU)
            handle.write(f"{tp},{fp},{fn},{int(tp > 0)},{ms:.3f}\n")
    return np.loadtxt(cache, delimiter=",", ndmin=2)


def stage_evaluate(max_seconds: float) -> None:
    cv2.setNumThreads(1)  # latency is measured on one core
    threadpool_limits(1)  # also for the matrix multiplication in the SVM
    deadline = time.monotonic() + max_seconds
    sets = load_sets()
    # Saved rows are only reused for the same settings and the same trained model.
    state = (RESULTS / "classical_thresholds.json").read_bytes()
    state += (RESULTS / "classical_localiser.json").read_bytes()
    state += (WEIGHTS / "hog_svm.joblib").read_bytes()
    state += (REPO_ROOT / "src" / "anpr" / "detection" / "fast_svm.py").read_bytes()
    cache_dir = REPO_ROOT / "data" / "processed" / "eval_cache" / md5(state).hexdigest()[:10]
    cache_dir.mkdir(parents=True, exist_ok=True)
    report: dict = {
        "iou_threshold": IOU,
        "bootstrap_samples": EVAL["bootstrap_samples"],
        "confidence": EVAL["confidence"],
        "machine": {"processor": platform.processor(), "opencv_threads": 1},
        "latency_note": "decoding the file is not timed",
        "results": {},
    }
    for set_name in ["val", "val_tkm", "test", "test_one_camera"]:
        items = sets[set_name]
        listed = md5("\n".join(i.path.name for i in items).encode()).hexdigest()[:8]
        for name, model in final_detectors().items():
            cache = cache_dir / f"{set_name}_{name}_{listed}.csv"
            rows = _timed_rows(model, items, cache, deadline)
            if rows is None:
                print(f"time budget used up in {set_name} {name}; run again to continue")
                return
            times = rows[:, 4]
            groups = [item.group for item in items]
            entry = {
                "images": len(items),
                "boxes": int(sum(len(i.boxes) for i in items)),
                "groups": len(set(groups)),
                "metrics": group_bootstrap(
                    rows[:, :4], groups, EVAL["bootstrap_samples"], EVAL["confidence"], CFG["seed"]
                ),
                "ms_per_image": {
                    "mean": float(np.mean(times)),
                    "p50": float(np.percentile(times, 50)),
                    "p95": float(np.percentile(times, 95)),
                },
            }
            report["results"].setdefault(set_name, {})[name] = entry
            print(set_name, name, "done", flush=True)
    save_json("classical_detection.json", report)
    print("evaluation complete")


# ---------------------------------------------------------------- gallery


def _cause(model: ClassicalDetector, item: Item, boxes: np.ndarray, scores: np.ndarray) -> str:
    """Why the first truth box of this image was not found. "" if it was."""
    kept, _ = model.select(boxes, scores)
    if len(kept) and (iou_matrix(item.boxes, kept) >= IOU).any():
        return ""
    overlaps = iou_matrix(item.boxes, boxes)
    best = overlaps.max() if overlaps.size else 0.0
    if best >= IOU:
        good = overlaps.max(axis=0) >= IOU
        if (scores[good] < model.score_threshold).all():
            return "verifier_rejected_plate"
        return "suppressed_by_overlapping_box"
    return "loose_or_partial_candidate" if best >= 0.1 else "no_candidate_near_plate"


def stage_gallery() -> None:
    items = load_sets()["val"]
    model = final_detectors()["with_svm"]
    found = proposals(model, items)
    failures = []
    for item, (boxes, scores) in zip(items, found, strict=True):
        cause = _cause(model, item, boxes, scores)
        if cause:
            plate = item.boxes[0]
            failures.append((cause, item, plate[3] - plate[1]))
    counts = Counter(cause for cause, _, _ in failures)
    rng = random.Random(CFG["seed"])
    size = min(CFG["gallery_size"], len(failures))
    # Share the gallery between causes in proportion, at least one each.
    share = {c: max(1, round(size * n / len(failures))) for c, n in counts.items()}
    while sum(share.values()) > size:
        share[max(share, key=share.get)] -= 1
    while sum(share.values()) < size:
        share[max(counts, key=lambda c: counts[c] - share[c])] += 1

    out = REPO_ROOT / "data" / "processed" / "failures"
    out.mkdir(parents=True, exist_ok=True)
    sheet = Image.new("RGB", (2000, 1600), "gray")
    slot = 0
    for cause, quota in sorted(share.items()):
        for _, item, _height in rng.sample([f for f in failures if f[0] == cause], quota):
            gray = load_gray(item.path)
            image = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
            thickness = max(2, image.shape[1] // 200)
            for box, colour in [(b, (0, 255, 0)) for b in item.boxes] + [
                (b, (255, 0, 0)) for b in model.detect(gray)[0][:5]
            ]:
                corners = box.astype(int)
                cv2.rectangle(image, tuple(corners[:2]), tuple(corners[2:]), colour, thickness)
            tile = Image.fromarray(image)
            tile.thumbnail((400, 370))
            canvas = Image.new("RGB", (400, 400), "white")
            canvas.paste(tile, (0, 25))
            from PIL import ImageDraw

            ImageDraw.Draw(canvas).text((4, 4), f"{slot}: {cause}", fill="black", font_size=16)
            sheet.paste(canvas, (400 * (slot % 5), 400 * (slot // 5)))
            canvas.save(out / f"{slot:02d}_{cause}.jpg")
            slot += 1
    sheet.save(out / "sheet.jpg", quality=85)

    heights = {c: [h for cc, _, h in failures if cc == c] for c in counts}
    save_json(
        "classical_failures.json",
        {
            "set": "val",
            "images": len(items),
            "missed_images": len(failures),
            "by_cause": dict(counts.most_common()),
            "missed_plates_under_24px_tall": int(sum(h < 24 for _, _, h in failures)),
            "median_missed_plate_height_px": {c: float(np.median(v)) for c, v in heights.items()},
        },
    )
    print(read_json("classical_failures.json"))


if __name__ == "__main__":
    stages = {
        "localiser": stage_localiser,
        "train": stage_train,
        "threshold": stage_threshold,
        "evaluate": stage_evaluate,
        "gallery": stage_gallery,
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=list(stages))
    parser.add_argument("--max-seconds", type=float, default=float("inf"), help="evaluate only")
    args = parser.parse_args()
    if args.stage == "evaluate":
        stage_evaluate(args.max_seconds)
    else:
        stages[args.stage]()
