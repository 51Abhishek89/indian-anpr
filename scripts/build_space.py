"""Collect exactly the files a Hugging Face Docker Space needs into dist/space.

Usage: python scripts/build_space.py
"""

import shutil

from anpr.config import REPO_ROOT, load_config

FILES = [
    "Dockerfile",
    "LICENSE",
    "WEIGHTS_LICENSE.md",
    ".dockerignore",
    "requirements-app.txt",
    "configs/app.yaml",
    "configs/classical.yaml",
    "results/classical_localiser.json",
    "results/classical_thresholds.json",
]

README = """---
title: Indian number plate reader
sdk: docker
app_port: 7860
license: agpl-3.0
---

Demo of https://github.com/51Abhishek89/indian-anpr (source code).

Licences: the code and the YOLO detector weights are AGPL-3.0 (see LICENSE). OCR
weights trained on Witvix data are non-commercial only (see WEIGHTS_LICENSE.md).
Uploads are not kept.

{status}
"""


def main() -> None:
    models = load_config("configs/app.yaml")["models"]
    out = REPO_ROOT / "dist" / "space"
    shutil.rmtree(out, ignore_errors=True)
    for name in FILES:
        (out / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO_ROOT / name, out / name)
    shutil.copytree(
        REPO_ROOT / "src" / "anpr",
        out / "src" / "anpr",
        ignore=shutil.ignore_patterns("__pycache__"),
    )

    wanted = [models["classical"]]
    stand_ins = []
    if (REPO_ROOT / models["detector"]).exists():
        wanted.append(models["detector"])
    else:
        stand_ins.append("detector (classical baseline used instead)")
    if (REPO_ROOT / models["ocr"]).exists():
        wanted.append(models["ocr"])
    else:
        wanted.append(models["ocr_placeholder"])
        stand_ins.append("OCR (untrained, the text is meaningless)")
    (out / "weights").mkdir()
    for name in wanted:
        shutil.copyfile(REPO_ROOT / name, out / name)

    status = f"**Placeholder models:** {', '.join(stand_ins)}." if stand_ins else ""
    (out / "README.md").write_text(README.format(status=status), encoding="utf-8")
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file()) / 2**20
    print(f"{out}: {size:.0f} MB, weights {[n.split('/')[-1] for n in wanted]}")
    if stand_ins:
        print("PLACEHOLDERS:", ", ".join(stand_ins))


if __name__ == "__main__":
    main()
