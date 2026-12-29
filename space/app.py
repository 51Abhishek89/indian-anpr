"""Entry point of the online demo: a Hugging Face Gradio SDK Space on ZeroGPU.

scripts/build_space.py copies this file to the root of the Space, next to src/.
All models are ONNX and run on the CPU, so visitors use no GPU quota.
"""

import os
import sys
import tempfile
from pathlib import Path

# Before gradio is imported: keep uploads in RAM where the system has a RAM disk.
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
RAM_DISK = Path("/dev/shm")
if RAM_DISK.is_dir() and os.access(RAM_DISK, os.W_OK):
    os.environ["TMPDIR"] = tempfile.tempdir = str(RAM_DISK)
    os.environ["GRADIO_TEMP_DIR"] = str(RAM_DISK / "gradio")

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import spaces  # noqa: E402  (must come before anything that could use CUDA)

from anpr.serve.pipeline import load_pipeline  # noqa: E402
from anpr.serve.ui import build_ui  # noqa: E402


@spaces.GPU
def unused_gpu_function() -> None:
    """Never called. A ZeroGPU Space is expected to declare a GPU function at
    startup; declaring one uses no quota."""


pipeline = load_pipeline()
demo = build_ui(pipeline)

if __name__ == "__main__":
    demo.launch(max_file_size=pipeline.settings["limits"]["max_bytes"], ssr_mode=False)
