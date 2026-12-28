"""Download the open licensed fonts of configs/ocr.yaml and check their hashes.

Usage: python scripts/download_fonts.py
"""

import hashlib
import urllib.request

from anpr.config import REPO_ROOT, load_config

URL = "https://raw.githubusercontent.com/google/fonts/{commit}/ofl/{dir}/{file}"


def main() -> None:
    config = load_config("configs/ocr.yaml")
    folder = REPO_ROOT / config["fonts_dir"]
    folder.mkdir(parents=True, exist_ok=True)
    for font in config["fonts"]:
        path = folder / font["file"]
        if not path.exists():
            url = URL.format(commit=config["fonts_commit"], **font)
            with urllib.request.urlopen(url, timeout=60) as response:
                path.write_bytes(response.read())
        if hashlib.sha256(path.read_bytes()).hexdigest() != font["sha256"]:
            raise SystemExit(f"{path.name}: SHA-256 does not match configs/ocr.yaml")
    print(f"{len(config['fonts'])} fonts ready in {folder}")


if __name__ == "__main__":
    main()
