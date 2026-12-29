"""Export trained weights to the ONNX files the demo loads.

Usage:
  python scripts/export_onnx.py --detector weights/detector.pt --imgsz 640
  python scripts/export_onnx.py --ocr weights/crnn_synth_witvix.pt
  python scripts/export_onnx.py --placeholder-ocr      (untrained, until OCR exists)

Needs torch (and ultralytics for the detector); the demo itself does not.
"""

import argparse
import shutil
from pathlib import Path

from anpr.config import REPO_ROOT, load_config


def export_ocr(weights: Path | None, target: Path) -> None:
    import torch

    from anpr.ocr import crnn

    shape = load_config("configs/app.yaml")["ocr"]
    torch.manual_seed(0)
    model = crnn.load(weights) if weights else crnn.CRNN().eval()
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        (torch.zeros(1, 1, shape["height"], shape["width"]),),
        str(target),
        input_names=["image"],
        output_names=["logits"],
        opset_version=17,
        dynamo=False,
    )


def export_detector(weights: Path, imgsz: int, target: Path) -> None:
    from ultralytics import YOLO

    made = YOLO(weights).export(format="onnx", imgsz=imgsz, simplify=False, device="cpu")
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(made, target)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detector", type=Path)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--ocr", type=Path)
    parser.add_argument("--placeholder-ocr", action="store_true")
    args = parser.parse_args()
    paths = load_config("configs/app.yaml")["models"]
    if not (args.detector or args.ocr or args.placeholder_ocr):
        parser.error("nothing to export")
    if args.detector:
        export_detector(args.detector, args.imgsz, REPO_ROOT / paths["detector"])
    if args.ocr:
        export_ocr(args.ocr, REPO_ROOT / paths["ocr"])
    if args.placeholder_ocr:
        export_ocr(None, REPO_ROOT / paths["ocr_placeholder"])


if __name__ == "__main__":
    main()
