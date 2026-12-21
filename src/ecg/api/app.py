"""FastAPI app: POST /v1/analyze, GET /health, GET /version.

Run with: uvicorn ecg.api.app:app. The model is loaded, and its hash checked, when this
module is imported, so a service with the wrong model file never starts.
"""

import json
import logging
import re
import time
import uuid
from typing import Annotated

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import JSONResponse

from ecg.api import inference
from ecg.api.schemas import AnalyzeResponse, Health, Version

logger = logging.getLogger("ecg.api")

# The body limit allows for the multipart wrapping; the 20 MB limit itself is checked on the
# file bytes.
MAX_BODY_BYTES = inference.MAX_UPLOAD_BYTES + 1024 * 1024
# A caller's X-Request-ID is echoed only if it is a short plain token, so it is safe to log.
REQUEST_ID_PATTERN = re.compile(r"[A-Za-z0-9._-]{1,64}")


class JsonFormatter(logging.Formatter):
    """One JSON object per line: the message dict plus time and level."""

    def format(self, record: logging.LogRecord) -> str:
        entry = {"time": self.formatTime(record), "level": record.levelname}
        entry |= record.msg if isinstance(record.msg, dict) else {"message": record.getMessage()}
        return json.dumps(entry)


def _setup_logging() -> None:
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(JsonFormatter())
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False


def create_app(model: inference.ServedModel | None = None) -> FastAPI:
    """The app around one loaded model."""
    _setup_logging()
    model = model or inference.load_model()
    app = FastAPI(title="ECG beat classifier (research demo)", version=model.metadata["model"])

    @app.middleware("http")
    async def log_requests(request: Request, call_next):
        start = time.perf_counter()
        request.state.details = {}
        request.state.request_id = request_id(request.headers.get("x-request-id"))
        header = request.headers.get("content-length")
        length = int(header) if header and header.isdigit() else None
        # Refusing here, before the body is read, keeps a huge or endless upload off the disk.
        if request.method == "POST" and length is None:
            response = _error(411, "a Content-Length header is required")
        elif length is not None and length > MAX_BODY_BYTES:
            response = _error(413, "upload larger than 20 MB")
        else:
            try:
                response = await call_next(request)
            except Exception:
                _log(request, 500, length, start)
                raise
        _log(request, response.status_code, length, start)
        response.headers["X-Request-ID"] = request.state.request_id
        return response

    @app.get("/health", response_model=Health)
    def health():
        return {"status": "ok", "model": model.metadata["model"]}

    @app.get("/version", response_model=Version)
    def version():
        meta = model.metadata
        return {
            "model": meta["model"],
            "onnx_sha256": meta["onnx_sha256"],
            "exported_at_commit": meta["exported_at_commit"],
            "frozen_model_commit": meta["frozen_model_commit"],
            "config_hash": meta["config_hash"],
            "feature_settings_hash": meta["feature_settings_hash"],
            "temperature": meta["temperature"],
            "conformal_q": model.q,
            "out_of_range_limit": model.limit,
            "headline_metrics": meta["headline_metrics"],
        }

    @app.post("/v1/analyze", response_model=AnalyzeResponse)
    def analyze(
        request: Request,
        files: Annotated[list[UploadFile], File(description="one .npy/.csv, or .hea plus .dat")],
        fs: Annotated[float | None, Form(description="Hz; .npy and .csv only")] = None,
        units: Annotated[str | None, Form(description='"mV"; .npy and .csv only')] = None,
        lead: Annotated[str | None, Form(description="WFDB lead; default MLII, then II")] = None,
    ):
        start = time.perf_counter()
        contents = {}
        size = 0
        for upload in files:
            name = upload.filename or ""
            if name in contents:
                return _error(422, f"two uploaded files are named {name!r}")
            contents[name] = upload.file.read(inference.MAX_UPLOAD_BYTES + 1 - size)
            size += len(contents[name])
            if size > inference.MAX_UPLOAD_BYTES:
                return _error(413, "upload larger than 20 MB")
        try:
            strip = inference.read_upload(contents, fs, units, lead)
            result = inference.analyze(strip, model)
        except inference.InputError as error:
            return _error(error.status, str(error))
        result["latency_ms"] = round((time.perf_counter() - start) * 1000, 1)
        request.state.details = {
            "fs": strip.fs,
            "n_samples": len(strip.signal),
            "n_beats": result["n_beats"],
            "out_of_range_warning": result["out_of_range"]["warning"],
        }
        return result

    return app


def request_id(header: str | None) -> str:
    """The caller's X-Request-ID if it is a plain token, otherwise a new random one."""
    if header and REQUEST_ID_PATTERN.fullmatch(header):
        return header
    return uuid.uuid4().hex[:12]


def _log(request: Request, status: int, length: int | None, start: float) -> None:
    """One log line per request, with sizes and timings only, never signal values."""
    logger.info(
        {
            "request_id": request.state.request_id,
            "method": request.method,
            "path": request.url.path,
            "status": status,
            "bytes": length or 0,
            "latency_ms": round((time.perf_counter() - start) * 1000, 1),
            **request.state.details,
        }
    )


def _error(status: int, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"detail": message})


app = create_app()
