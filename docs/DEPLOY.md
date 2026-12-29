# Deploying the demo

One container serves the Gradio page at `/`, `POST /predict` and `GET /health` on
port 7860. The Dockerfile has not been built yet: Docker is not installed on the
development laptop, so the first Space build is its first test.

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

## 2. Try it locally

```powershell
uvicorn anpr.serve.api:create_app --factory --port 7860
# open http://localhost:7860
curl.exe -F "file=@photo.jpg" http://localhost:7860/predict
```

## 3. Hugging Face Spaces

1. Create a free account at https://huggingface.co.
2. Create the Space: https://huggingface.co/new-space. Name `indian-anpr`, SDK
   **Docker** (blank template), hardware **CPU basic** (free), visibility as you like.
3. Create a token with **write** access: https://huggingface.co/settings/tokens.
4. Log in. Paste the token only at the prompt, never into a file or a chat.

```powershell
hf auth login
python scripts/build_space.py
hf upload YOUR_USERNAME/indian-anpr dist/space . --repo-type=space
```

5. Watch the build on the Space page (Logs). When it says Running, check
   `https://YOUR_USERNAME-indian-anpr.hf.space/health`. `placeholders` must be empty
   for the final demo.

To update a model, export it again and repeat `build_space.py` and `hf upload`.

## Licences of what is deployed

- YOLO detector: AGPL-3.0. A public Space must link to the source code (the
  generated Space README and the demo page do). The repo's `LICENSE` is AGPL-3.0.
- OCR weights trained on Witvix: CC BY-NC 4.0, non-commercial (`WEIGHTS_LICENSE.md`).
- `hog_svm.joblib` is a pickle file made by this project. Only load your own.

## Uploads

Photos are decoded in memory. The API keeps the upload in RAM. Gradio stores an
upload in `GRADIO_TEMP_DIR` (RAM in the container); the app deletes it as soon as
it has read it, and leftovers are purged after about a minute. Result images are
sent inline and not written to disk.
