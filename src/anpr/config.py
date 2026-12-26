"""YAML config loading."""

from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | Path = "configs/data.yaml") -> dict[str, Any]:
    """Load a YAML config. Relative paths are resolved against the repo root."""
    path = Path(path)
    if not path.is_absolute():
        path = REPO_ROOT / path
    with path.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)
