import io
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from anpr.config import load_config
from anpr.ocr.ctc import CHARSET, encode
from anpr.serve.api import create_app
from anpr.serve.images import BadImage, decode
from anpr.serve.models import ctc_read, decode_yolo, letterbox
from anpr.serve.pipeline import Pipeline
from anpr.serve.ui import read_and_delete, report

SETTINGS = load_config("configs/app.yaml")
LIMITS = SETTINGS["limits"]


def png(width: int = 200, height: int = 100) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), (120, 120, 120)).save(buffer, "PNG")
    return buffer.getvalue()


def one_plate(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return np.array([[10.0, 10.0, 110.0, 40.0]]), np.array([0.9])


def fake(confidence: float = 0.9, text: str = "MHI2AB1234", **extra) -> Pipeline:
    return Pipeline({"classical": one_plate}, lambda gray: (text, confidence), SETTINGS, **extra)


def client(pipeline: Pipeline) -> TestClient:
    return TestClient(create_app(pipeline, ui=False))


def post(test: TestClient, data: bytes):
    return test.post("/predict", files={"file": ("photo.png", data, "image/png")})


def test_predict_reads_and_corrects_a_plate() -> None:
    body = post(client(fake()), png()).json()
    [plate] = body["plates"]
    assert plate["text"] == "MH12AB1234" and plate["status"] == "ok"
    assert set(body["timings_ms"]) == {"detect", "clean", "read", "total"}


@pytest.mark.parametrize(
    "pipeline", [fake(confidence=0.1), fake(text="ZZ"), fake(placeholders=["ocr"])]
)
def test_doubtful_reads_are_not_sure(pipeline: Pipeline) -> None:
    [plate] = post(client(pipeline), png()).json()["plates"]
    assert plate["status"] == "not sure" and plate["text"] is None and plate["reasons"]


def test_health_lists_placeholders() -> None:
    body = client(fake(placeholders=["detector"])).get("/health").json()
    assert body == {"status": "ok", "detectors": ["classical"], "placeholders": ["detector"]}


@pytest.mark.parametrize(
    ("data", "status"),
    [(b"", 400), (b"not an image", 415), (png(10, 10), 400), (b"0" * (9 * 2**20), 413)],
)
def test_bad_uploads_are_refused(data: bytes, status: int) -> None:
    assert post(client(fake()), data).status_code == status


def test_too_many_pixels_is_refused_from_the_header() -> None:
    with pytest.raises(BadImage) as error:
        decode(png(200, 100), LIMITS | {"max_pixels": 100})
    assert error.value.status == 413


def test_uploads_are_not_written_to_disk(monkeypatch) -> None:
    import tempfile

    def forbidden(*args, **kwargs):
        raise AssertionError("an upload was about to be written to disk")

    pipeline = client(fake())
    monkeypatch.setattr(tempfile.SpooledTemporaryFile, "rollover", forbidden)
    large = np.random.default_rng(0).integers(0, 255, (900, 900, 3), np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(large).save(buffer, "PNG")  # above the parser's 1 MB default
    assert len(buffer.getvalue()) > 2**20
    assert post(pipeline, buffer.getvalue()).status_code == 200


def test_page_deletes_the_upload_and_reports_inline(tmp_path: Path) -> None:
    path = tmp_path / "photo.png"
    path.write_bytes(png())
    rgb = decode(read_and_delete(str(path)), LIMITS)
    assert not path.exists()
    page = report(rgb, fake(confidence=0.1))
    assert "Not sure" in page and "data:image/jpeg;base64" in page
    assert "YOLO model is not added yet" in page


def test_ctc_confidence() -> None:
    labels = [*encode("A"), 0, *encode("1")]
    logits = np.full((3, len(CHARSET) + 1), -20.0)
    logits[np.arange(3), labels] = 20.0
    text, confidence = ctc_read(logits)
    assert text == "A1" and confidence == pytest.approx(1.0)
    assert ctc_read(np.zeros((3, 37))) == ("", 0.0)


def test_yolo_output_is_mapped_back_to_the_image() -> None:
    rgb = np.zeros((100, 200, 3), np.uint8)
    canvas, scale, pad = letterbox(rgb, 640)
    assert canvas.shape == (640, 640, 3) and np.allclose(scale, 3.2) and pad == (0, 160)
    # 260 * 640 / 350 is not whole, so the two axes get different factors.
    _, factors, _ = letterbox(np.zeros((260, 350, 3), np.uint8), 640)
    assert np.allclose(factors, [640 / 350, 475 / 260] * 2)
    output = np.array([[32, 192, 320, 256, 0.9, 0], [0, 0, 5, 5, 0.1, 0]], np.float32)
    boxes, scores = decode_yolo(output, scale, pad, rgb.shape, 0.25, 0.5)
    assert np.allclose(boxes, [[10, 10, 100, 30]]) and len(scores) == 1
    # The raw format: (cx, cy, w, h, class score) per column, with a duplicate.
    raw = np.array([[176, 224, 288, 64, 0.9], [177, 224, 288, 64, 0.8]] + [[0] * 5] * 5).T
    boxes, scores = decode_yolo(raw.astype(np.float32), scale, pad, rgb.shape, 0.25, 0.7)
    assert np.allclose(boxes, [[10, 10, 100, 30]]) and len(scores) == 1
