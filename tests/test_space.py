"""The Space files agree with the local app. No weights needed."""

import sys

from anpr.config import REPO_ROOT

sys.path.insert(0, str(REPO_ROOT / "scripts"))
from build_space import FILES, readme  # noqa: E402


def pins(name: str) -> dict[str, str]:
    lines = (REPO_ROOT / name).read_text(encoding="utf-8").splitlines()
    return dict(line.split("==") for line in lines if "==" in line)


def test_space_uses_the_same_versions_as_the_local_app() -> None:
    space, local = pins("space/requirements.txt"), pins("requirements-app.txt")
    assert space.items() <= local.items()
    assert f"sdk_version: {local['gradio']}\n" in readme("")


def test_space_is_a_gradio_space_without_torch_or_gradio_pins() -> None:
    text = readme("")
    assert "sdk: gradio\n" in text and "license: agpl-3.0\n" in text
    assert "torch" not in pins("space/requirements.txt")
    assert "gradio" not in pins("space/requirements.txt")
    assert all((REPO_ROOT / source).exists() for source in FILES)
