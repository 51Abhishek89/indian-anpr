"""FastAPI service with the Gradio page mounted at /.

Run: uvicorn anpr.serve.api:create_app --factory --port 7860
"""

from typing import Annotated

import gradio as gr
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from starlette.formparsers import MultiPartParser

from anpr.serve.images import BadImage, decode
from anpr.serve.pipeline import Pipeline, load_pipeline
from anpr.serve.ui import build_ui

OVERHEAD = 64 * 1024  # multipart headers around the file


class TooLarge(Exception):
    pass


class BodyLimit:
    """Refuse request bodies above `limit`, whether or not they declare a length."""

    def __init__(self, app, limit: int) -> None:
        self.app, self.limit = app, limit

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        refuse = JSONResponse({"detail": "Request body is too large."}, status_code=413)
        length = dict(scope["headers"]).get(b"content-length", b"0")
        if length.isdigit() and int(length) > self.limit:
            return await refuse(scope, receive, send)
        seen = 0
        started = False

        async def counted():
            nonlocal seen
            message = await receive()
            seen += len(message.get("body", b""))
            if seen > self.limit:
                raise TooLarge
            return message

        async def tracked(message):
            nonlocal started
            started = True
            await send(message)

        try:
            await self.app(scope, counted, tracked)
        except TooLarge:
            if not started:
                await refuse(scope, receive, send)


def create_app(pipeline: Pipeline | None = None, ui: bool = True) -> FastAPI:
    pipeline = pipeline or load_pipeline()
    limits = pipeline.settings["limits"]
    body_limit = limits["max_bytes"] + OVERHEAD
    # Uploads stay in memory: the parser would write larger ones to a temporary file.
    MultiPartParser.spool_max_size = body_limit
    app = FastAPI(title="Indian ANPR")

    @app.get("/health")
    def health() -> dict:
        return {
            "status": "ok",
            "detectors": list(pipeline.detectors),
            "placeholders": pipeline.placeholders,
        }

    @app.post("/predict")
    def predict(file: Annotated[UploadFile, File()], detector: str | None = None) -> dict:
        if detector is not None and detector not in pipeline.detectors:
            raise HTTPException(400, f"detector must be one of {list(pipeline.detectors)}")
        try:
            rgb = decode(file.file.read(limits["max_bytes"] + 1), limits)
        except BadImage as error:
            raise HTTPException(error.status, str(error)) from error
        result = pipeline(rgb, detector)
        return {
            "detector": result.detector,
            "placeholders": pipeline.placeholders,
            "plates": [
                {
                    "box": p.box,
                    "detector_score": p.detector_score,
                    "text": p.text if p.sure else None,
                    "status": "ok" if p.sure else "not sure",
                    "reasons": p.reasons,
                    "best_guess": p.text,
                    "confidence": p.confidence,
                }
                for p in result.plates
            ],
            "timings_ms": result.timings_ms,
        }

    if ui:
        app = gr.mount_gradio_app(
            app, build_ui(pipeline), path="", max_file_size=limits["max_bytes"]
        )
    app.add_middleware(BodyLimit, limit=body_limit)
    return app
