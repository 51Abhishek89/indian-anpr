"""Download the datasets named in configs/data.yaml with the Kaggle CLI.

The CLI reads its own credentials. This script never touches them.

Usage: python scripts/download_data.py [--config configs/data.yaml] [--all]
"""

import argparse
import subprocess

from anpr.config import REPO_ROOT, load_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--all", action="store_true", help="also fetch audit-only datasets")
    args = parser.parse_args()
    config = load_config(args.config)
    for name, spec in config["datasets"].items():
        if spec["role"] != "primary" and not args.all:
            continue
        target = REPO_ROOT / config["raw_dir"] / name
        if target.exists() and any(target.iterdir()):
            print(f"{name}: already present, skipping")
            continue
        target.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["kaggle", "datasets", "download", spec["kaggle_ref"], "-p", str(target), "--unzip"],
            check=True,
        )


if __name__ == "__main__":
    main()
