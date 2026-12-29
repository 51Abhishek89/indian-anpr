"""The Gradio page. Images are returned inline, so no result is written to disk,
and the uploaded file is deleted as soon as it has been read into memory."""

import base64
import html
from pathlib import Path

import cv2
import gradio as gr
import numpy as np

from anpr.serve.images import BadImage, decode
from anpr.serve.pipeline import Pipeline, Result

COLOURS = {"yolo": (30, 144, 255), "classical": (255, 140, 0)}


def read_and_delete(path: str) -> bytes:
    file = Path(path)
    try:
        return file.read_bytes()
    finally:
        file.unlink(missing_ok=True)


def inline(image: np.ndarray, max_side: int = 900) -> str:
    scale = min(max_side / max(image.shape[:2]), 1.0)
    if scale < 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    data = base64.b64encode(cv2.imencode(".jpg", image)[1].tobytes()).decode()
    return f'<img src="data:image/jpeg;base64,{data}" style="max-width:100%">'


def draw(rgb: np.ndarray, results: list[Result]) -> np.ndarray:
    canvas = rgb.copy()
    thickness = max(round(max(rgb.shape[:2]) / 300), 2)
    for result in results:
        for plate in result.plates:
            x1, y1, x2, y2 = plate.box
            cv2.rectangle(canvas, (x1, y1), (x2, y2), COLOURS[result.detector], thickness)
    return canvas


def _milliseconds(timings: dict) -> str:
    return ", ".join(f"{name} {value:.0f} ms" for name, value in timings.items())


def report(rgb: np.ndarray, pipeline: Pipeline) -> str:
    results = [pipeline(rgb, name) for name in pipeline.detectors]
    main = results[0]
    parts = ["<h3>Result</h3>"]
    if not main.plates:
        parts.append("<p><b>Not sure:</b> no plate found.</p>")
    for plate in main.plates:
        text = html.escape(plate.text or "(nothing read)")
        if plate.sure:
            parts.append(
                f"<p style='font-size:1.6em'><b>{text}</b> (confidence {plate.confidence:.2f})</p>"
            )
        else:
            why = html.escape(", ".join(plate.reasons))
            parts.append(
                f"<p style='font-size:1.6em'><b>Not sure</b>: {text} "
                f"(confidence {plate.confidence:.2f}; {why})</p>"
            )

    parts.append("<h3>Step by step</h3>")
    parts.append(f"<p>1. Detect ({main.detector}): {len(main.plates)} plate(s)</p>")
    parts.append(inline(draw(rgb, [main])))
    for i, plate in enumerate(main.plates, 1):
        parts.append(
            f"<p><b>Plate {i}</b>, detector score {plate.detector_score:.2f}</p>"
            f"<p>2. Crop</p>{inline(plate.crop, 400)}"
            f"<p>3. Clean (grayscale, two lines side by side)</p>{inline(plate.cleaned, 400)}"
            f"<p>4. Read: <code>{html.escape(plate.raw_text)}</code></p>"
            f"<p>5. Correct format: <code>{html.escape(plate.text)}</code></p>"
        )

    parts.append("<h3>Classical against YOLO</h3>")
    if "yolo" not in pipeline.detectors:
        parts.append("<p>The YOLO model is not added yet. Only the classical detector ran.</p>")
    rows = "".join(
        f"<tr><td>{r.detector}</td><td>{len(r.plates)}</td>"
        f"<td>{html.escape(', '.join(p.text if p.sure else 'not sure' for p in r.plates))}</td>"
        f"<td>{_milliseconds(r.timings_ms)}</td></tr>"
        for r in results
    )
    parts.append(
        "<table><tr><th>Detector</th><th>Plates</th><th>Text</th><th>Timings</th></tr>"
        f"{rows}</table>"
    )
    if len(results) > 1:
        parts.append("<p>Blue: YOLO. Orange: classical.</p>" + inline(draw(rgb, results)))
    return "".join(parts)


def banner(pipeline: Pipeline) -> str:
    notes = {
        "detector": "PLACEHOLDER detector: the trained YOLO model is not added yet, so the "
        "classical baseline finds the plates.",
        "ocr": "PLACEHOLDER OCR: an untrained network. The plate text is meaningless.",
    }
    return "\n\n".join(f"**{notes[name]}**" for name in pipeline.placeholders)


def build_ui(pipeline: Pipeline) -> gr.Blocks:
    limit = pipeline.settings["limits"]

    def process(path: str | None):
        if not path:
            return gr.update(), gr.update()
        try:
            rgb = decode(read_and_delete(path), limit)
        except BadImage as error:
            return None, f"<p><b>{html.escape(str(error))}</b></p>"
        return None, report(rgb, pipeline)

    with gr.Blocks(
        title="Indian number plate reader", analytics_enabled=False, delete_cache=(60, 60)
    ) as demo:
        gr.Markdown("# Indian number plate reader")
        if pipeline.placeholders:
            gr.Markdown(banner(pipeline))
        gr.Markdown(
            f"Upload a JPEG, PNG or WebP photo up to {limit['max_bytes'] // 2**20} MB. "
            "Photos are processed in memory and not kept. Number plates are personal data: "
            "upload only photos you have the right to use."
        )
        upload = gr.File(label="Photo", file_types=[".jpg", ".jpeg", ".png", ".webp"])
        output = gr.HTML()
        upload.upload(process, upload, [upload, output])
        gr.Markdown(
            "[Source code](https://github.com/51Abhishek89/indian-anpr), AGPL-3.0. "
            "OCR weights trained on Witvix data are non-commercial only."
        )
    return demo
