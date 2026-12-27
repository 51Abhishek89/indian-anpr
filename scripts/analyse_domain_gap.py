"""Why does the frozen Phase 1 detector do worse on tkm and deepakat than on val?

Analysis only: nothing here changes the detector. For every truth box it records
the plate's size and shape, whether it passes the candidate filters, and at which
stage it was lost. Aggregates go to results/classical_domain_gap.json; the images
of a few misses are saved locally under data/processed/domain_gap/.

Usage: python scripts/analyse_domain_gap.py
"""

import json
import random

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from run_classical import CFG, IOU, RESULTS, final_detectors

from anpr.config import REPO_ROOT
from anpr.data.detection_sets import load_gray, load_sets
from anpr.detection.localise import shrink
from anpr.metrics import iou_matrix

SETS = ["val", "val_tkm", "test_one_camera"]
OUT = REPO_ROOT / "data" / "processed" / "domain_gap"


def main() -> None:
    model = final_detectors()["with_svm"]
    limits = model.limits
    sets = load_sets()
    rng = random.Random(CFG["seed"])
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {}
    for set_name in SETS:
        rows, missed_images = [], []
        for item in sets[set_name]:
            gray = load_gray(item.path)
            small, scale = shrink(gray, model.max_side)
            boxes, scores = model.propose(gray)
            kept, _ = model.select(boxes, scores)
            any_missed = False
            for truth in item.boxes:
                width, height = (truth[2:] - truth[:2]) / scale
                area = width * height / small.size
                aspect = width / max(height, 1e-9)
                crop = gray[
                    int(max(truth[1], 0)) : int(truth[3]), int(max(truth[0], 0)) : int(truth[2])
                ]
                found = len(kept) and iou_matrix([truth], kept).max() >= IOU
                overlaps = iou_matrix([truth], boxes)[0]
                best = overlaps.max() if overlaps.size else 0.0
                if found:
                    stage = "found"
                elif best >= IOU:
                    passed = scores[overlaps >= IOU] >= model.score_threshold
                    stage = "suppressed" if passed.any() else "verifier_rejected"
                else:
                    stage = "loose_candidate" if best >= 0.1 else "no_candidate"
                any_missed |= stage != "found"
                rows.append(
                    {
                        "stage": stage,
                        "plate_height_px": height,
                        "plate_width_px": width,
                        "area_share": area,
                        "aspect": aspect,
                        "below_min_height": height < limits.min_height,
                        "outside_area_limits": not limits.area[0] <= area <= limits.area[1],
                        "outside_aspect_limits": not limits.aspect[0] <= aspect <= limits.aspect[1],
                        "two_line_shape": aspect < 2.5,
                        "contrast": float(crop.std()) if crop.size else 0.0,
                    }
                )
            if any_missed:
                missed_images.append((item, kept))

        table = pd.DataFrame(rows)
        flags = [c for c in table.columns if table[c].dtype == bool]
        summary[set_name] = {
            "images": len(sets[set_name]),
            "plates": len(table),
            "plates_per_image": len(table) / len(sets[set_name]),
            "median": {
                k: float(table[k].median())
                for k in [
                    "plate_height_px",
                    "plate_width_px",
                    "area_share",
                    "aspect",
                    "contrast",
                ]
            },
            "share": {k: float(table[k].mean()) for k in flags},
            "stage_share": table["stage"].value_counts(normalize=True).to_dict(),
            "candidate_recall": float(
                table["stage"].isin(["found", "suppressed", "verifier_rejected"]).mean()
            ),
            "by_box_shape": {
                label: {
                    "plates": int(len(part)),
                    "recall": float((part["stage"] == "found").mean()) if len(part) else None,
                    "verifier_rejected": float((part["stage"] == "verifier_rejected").mean())
                    if len(part)
                    else None,
                }
                for label, part in [
                    ("under_2.5_to_1", table[table["two_line_shape"]]),
                    ("2.5_to_1_and_wider", table[~table["two_line_shape"]]),
                ]
            },
            "recall_by_plate_height_px": {
                label: {
                    "plates": int(len(part)),
                    "recall": float((part["stage"] == "found").mean()) if len(part) else None,
                }
                for label, low, high in [
                    ("under_16", 0, 16),
                    ("16_to_24", 16, 24),
                    ("24_to_40", 24, 40),
                    ("40_and_over", 40, np.inf),
                ]
                for part in [table[table["plate_height_px"].between(low, high, inclusive="left")]]
            },
        }

        sheet = Image.new("RGB", (1600, 800), "white")
        for slot, (item, kept) in enumerate(rng.sample(missed_images, min(8, len(missed_images)))):
            image = cv2.cvtColor(load_gray(item.path), cv2.COLOR_GRAY2RGB)
            thickness = max(2, image.shape[1] // 250)
            for box, colour in [(b, (0, 255, 0)) for b in item.boxes] + [
                (b, (255, 0, 0)) for b in kept[:5]
            ]:
                corners = box.astype(int)
                cv2.rectangle(image, tuple(corners[:2]), tuple(corners[2:]), colour, thickness)
            tile = Image.fromarray(image)
            tile.thumbnail((400, 400))
            sheet.paste(tile, (400 * (slot % 4), 400 * (slot // 4)))
        sheet.save(OUT / f"{set_name}.jpg", quality=85)

    text = json.dumps({"note": "sizes are at the detector's working scale", **summary}, indent=2)
    (RESULTS / "classical_domain_gap.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
