"""Download the datasets named in configs/data.yaml.

Kaggle datasets use the Kaggle CLI, which reads its own credentials. This script
never touches them. Open Images has its own script. Model weight files that come
bundled with a dataset are deleted unopened.

Usage: python scripts/download_data.py [--all] [--only NAME ...]
"""

import argparse
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

from anpr.config import REPO_ROOT, load_config
from anpr.data.hashing import md5_file

WEIGHT_SUFFIXES = {".pt", ".pth", ".pkl", ".ckpt"}


def fetch_zenodo(spec: dict, target: Path) -> None:
    archive = target / "number_plate.zip"
    if not archive.exists():
        urllib.request.urlretrieve(spec["url"], archive)
    if md5_file(archive) != spec["md5"]:
        raise SystemExit(f"{archive}: MD5 does not match configs/data.yaml")
    # ZipFile.extractall drops absolute paths and `..` components.
    zipfile.ZipFile(archive).extractall(target / "extracted")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="also fetch audit-only datasets")
    parser.add_argument("--only", nargs="+", help="dataset names from configs/data.yaml")
    args = parser.parse_args()
    config = load_config()
    for name, spec in config["datasets"].items():
        if args.only and name not in args.only:
            continue
        if spec.get("audit_only") and not args.all:
            continue
        target = REPO_ROOT / config["raw_dir"] / spec["dir"]
        if target.exists() and any(target.iterdir()):
            print(f"{name}: already present, skipping")
            continue
        target.mkdir(parents=True, exist_ok=True)
        if spec["kind"] == "kaggle":
            subprocess.run(
                ["kaggle", "datasets", "download", spec["ref"], "-p", str(target), "--unzip"],
                check=True,
            )
        elif spec["kind"] == "zenodo":
            fetch_zenodo(spec, target)
        else:
            script = REPO_ROOT / "scripts" / "download_open_images.py"
            subprocess.run([sys.executable, str(script)], check=True)
        for path in target.rglob("*"):
            if path.suffix.lower() in WEIGHT_SUFFIXES:
                path.unlink()


if __name__ == "__main__":
    main()
