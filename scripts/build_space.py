"""Collect exactly the files the Hugging Face Gradio Space needs into dist/space.

Usage: python scripts/build_space.py
"""

import shutil

from anpr.config import REPO_ROOT, load_config

FILES = {  # source in the repo: path in the Space
    "space/app.py": "app.py",
    "space/requirements.txt": "requirements.txt",
    "LICENSE": "LICENSE",
    "WEIGHTS_LICENSE.md": "WEIGHTS_LICENSE.md",
    "configs/app.yaml": "configs/app.yaml",
    "configs/classical.yaml": "configs/classical.yaml",
    "results/classical_localiser.json": "results/classical_localiser.json",
    "results/classical_thresholds.json": "results/classical_thresholds.json",
}
PYTHON_VERSION = "3.12.12"  # one of the versions ZeroGPU supports

README = """---
title: Indian number plate reader
sdk: gradio
sdk_version: {gradio_version}
python_version: "{python_version}"
app_file: app.py
license: agpl-3.0
---

Demo of https://github.com/51Abhishek89/indian-anpr (source code).

Licences: the code and the YOLO detector weights are AGPL-3.0 (see LICENSE). OCR
weights trained on Witvix data are non-commercial only (see WEIGHTS_LICENSE.md).
Uploads are not kept.

This online demo uses Gradio only. The source repository also has a FastAPI
service (`/predict`, `/health`) and a Dockerfile for local use.

{status}
"""


def gradio_version() -> str:
    """The version pinned for local use, so that the Space runs the same one."""
    pins = (REPO_ROOT / "requirements-app.txt").read_text(encoding="utf-8").split()
    return next(p.split("==")[1] for p in pins if p.startswith("gradio=="))


def readme(status: str) -> str:
    return README.format(
        gradio_version=gradio_version(), python_version=PYTHON_VERSION, status=status
    )


def main() -> None:
    models = load_config("configs/app.yaml")["models"]
    out = REPO_ROOT / "dist" / "space"
    shutil.rmtree(out, ignore_errors=True)
    for source, target in FILES.items():
        (out / target).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO_ROOT / source, out / target)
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
    (out / "README.md").write_text(readme(status), encoding="utf-8")
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file()) / 2**20
    print(f"{out}: {size:.0f} MB, weights {[n.split('/')[-1] for n in wanted]}")
    if stand_ins:
        print("PLACEHOLDERS:", ", ".join(stand_ins))


if __name__ == "__main__":
    main()
