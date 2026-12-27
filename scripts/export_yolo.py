"""Export the detector data in YOLO format.

Usage: python scripts/export_yolo.py [--out data/yolo]
"""

import argparse
import json
from pathlib import Path

from anpr.config import REPO_ROOT, load_config
from anpr.train.yolo_data import export


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "data" / "yolo")
    args = parser.parse_args()
    counts = export(REPO_ROOT / load_config()["raw_dir"], args.out)
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
