# Deploying the demo

There are two ways to run the demo, from the same pipeline and page:

| Where | What runs | Files |
|---|---|---|
| Online (Hugging Face) | **Gradio only**: the page, no REST API | `space/app.py`, `space/requirements.txt` |
| Local | FastAPI (`/predict`, `/health`) with the Gradio page at `/`, optionally in Docker | `src/anpr/serve/api.py`, `Dockerfile` |

The online demo is a free Gradio SDK Space on ZeroGPU, because Docker and CPU
Basic Spaces now need a paid plan. All models are ONNX and run on the CPU. The one
`@spaces.GPU` function in `space/app.py` is empty and never called, so visitors use
no GPU quota.

The Dockerfile has not been built: Docker is not installed on the development
laptop.

## 1. Put the final models in (each can be done separately)

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
pip install onnx==1.24.0
# Detector: done. best.pt of the selected run, copied to weights\detector.pt, then
python scripts/export_onnx.py --detector weights/detector.pt --imgsz 640
python scripts/check_onnx.py --weights weights/detector.pt
# OCR: after scripts/select_crnn.py
python scripts/export_onnx.py --ocr weights/crnn_synth_witvix.pt
# Until OCR is trained only:
python scripts/export_onnx.py --placeholder-ocr
```

Then set the threshold marked TODO in `configs/app.yaml` from val results, and set
`ocr.preprocess` and `ocr.format_correction` to the val-selected setting in
`results/ocr_val_<name>.json`.

## 2. Try it locally (FastAPI)

```powershell
uvicorn anpr.serve.api:create_app --factory --port 7860
# open http://localhost:7860
curl.exe -F "file=@photo.jpg" http://localhost:7860/predict
```

To run exactly what the Space runs:

```powershell
python scripts/build_space.py
$env:PYTHONDONTWRITEBYTECODE=1; python dist/space/app.py
```

## 3. Hugging Face Space (Gradio SDK, ZeroGPU)

1. The Space: SDK **Gradio**, hardware **ZeroGPU** (Space Settings). A free account
   can host ZeroGPU Spaces if its email is verified and it is older than 30 days
   (ZeroGPU docs, read 2026-12-30).
2. Create a token with **write** access: https://huggingface.co/settings/tokens.
3. Log in. Paste the token only at the prompt, never into a file or a chat.

```powershell
hf auth login
python scripts/build_space.py
hf upload 32Abhishek99/indian-anpr dist/space . --repo-type=space
```

4. Watch Logs on the Space page until it says Running, then upload a photo you have
   the right to use. The page must show only the OCR placeholder notice (none in
   the final demo).

`build_space.py` sets the Space README: `sdk: gradio`, `sdk_version` equal to the
local Gradio pin, `python_version: "3.12.12"`, `license: agpl-3.0`. `torch` is not
installed: the `spaces` package treats it as optional and no model needs it. This
has been checked in the package source and by running `app.py` locally, **not** on
ZeroGPU itself.

To update a model, export it again and repeat `build_space.py` and `hf upload`.

## Licences of what is deployed

- YOLO detector: AGPL-3.0. A public Space must link to the source code (the
  generated Space README and the demo page do). The repo's `LICENSE` is AGPL-3.0.
- OCR weights trained on Witvix: CC BY-NC 4.0, non-commercial (`WEIGHTS_LICENSE.md`).
- `hog_svm.joblib` is a pickle file made by this project. Only load your own.

## Uploads

Photos are decoded in memory and never saved by the app. Gradio first stores an
upload as a temporary file: in RAM (`/dev/shm`) where the system has it, as in the
Docker image and the Space setup; on Windows in the user's temp folder. The app
deletes it as soon as it has read it, and leftovers are purged after about a
minute. The local API keeps its upload in RAM. Result images are sent inline and
not written to disk.
