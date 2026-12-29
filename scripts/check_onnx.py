"""Does the ONNX detector, run through the app's code, match the PyTorch model?

Both see the same square letterboxed input (Ultralytics rect=False). Boxes are
paired by overlap on the val and val_tkm images. No test image is read.

Usage: python scripts/check_onnx.py --weights weights/detector.pt
"""

import argparse
import json
from hashlib import md5
from pathlib import Path

import numpy as np

from anpr.config import REPO_ROOT, load_config
from anpr.data.detection_sets import load_sets
from anpr.data.index import load_rgb
from anpr.metrics import iou_matrix
from anpr.serve.models import YoloDetector

OUT = REPO_ROOT / "results" / "detector" / "onnx_check.json"
CONFIDENCE, MATCH_IOU = 0.25, 0.99


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    args = parser.parse_args()
    import ultralytics

    ultralytics.settings.update({"sync": False})
    app = load_config("configs/app.yaml")
    nms_iou = app["detector"]["nms_iou"]
    onnx_path = REPO_ROOT / app["models"]["detector"]
    exported = YoloDetector(onnx_path, {"confidence": CONFIDENCE, "nms_iou": nms_iou})
    model = ultralytics.YOLO(args.weights)

    sets = load_sets()
    items = sets["val"] + sets["val_tkm"]
    boxes_torch = boxes_onnx = matched = 0
    ious, score_gaps = [], []
    for item in items:
        rgb = np.asarray(load_rgb(item.path))
        found = model.predict(
            np.ascontiguousarray(rgb[..., ::-1]),
            imgsz=exported.size,
            rect=False,
            conf=CONFIDENCE,
            iou=nms_iou,
            device="cpu",
            verbose=False,
        )[0].boxes
        first, first_scores = found.xyxy.numpy(), found.conf.numpy()
        second, second_scores = exported(rgb)
        boxes_torch += len(first)
        boxes_onnx += len(second)
        if len(first) and len(second):
            overlaps = iou_matrix(first, second)
            used: set[int] = set()
            for i, row in enumerate(overlaps):
                j = max(
                    (j for j in range(len(second)) if j not in used),
                    key=lambda j: row[j],
                    default=None,
                )
                if j is not None and row[j] >= MATCH_IOU:
                    used.add(j)
                    matched += 1
                    ious.append(float(row[j]))
                    score_gaps.append(abs(float(first_scores[i]) - float(second_scores[j])))

    report = {
        "weights_md5": md5(args.weights.read_bytes()).hexdigest(),
        "onnx_md5": md5(onnx_path.read_bytes()).hexdigest(),
        "imgsz": exported.size,
        "images": len(items),
        "confidence": CONFIDENCE,
        "match_iou": MATCH_IOU,
        "boxes_pytorch": boxes_torch,
        "boxes_onnx": boxes_onnx,
        "matched": matched,
        "lowest_matched_iou": min(ious, default=None),
        "largest_score_difference": max(score_gaps, default=None),
    }
    OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
