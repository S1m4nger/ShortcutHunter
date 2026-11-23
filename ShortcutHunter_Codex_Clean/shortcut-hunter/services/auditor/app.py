"""Internal HTTP entry points for model inspection and audit jobs."""

import asyncio
import json
import logging
import os
from pathlib import Path
import signal
import struct
import sys

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.datastructures import UploadFile
from starlette.exceptions import HTTPException
from starlette.requests import ClientDisconnect

MAX_FILE_BYTES = 10 * 1024 * 1024
MAX_CONFIG_BYTES = 16 * 1024
MAX_BODY_BYTES = 3 * MAX_FILE_BYTES + MAX_CONFIG_BYTES + 64 * 1024
FRAME = struct.Struct("!I")
WORKER = Path(__file__).with_name("worker.py")
WORKER_TIMEOUT = max(1, min(120, int(os.environ.get("AUDITOR_TIMEOUT_SECONDS", "110"))))
SLOTS = asyncio.Lock()
LOGGER = logging.getLogger("uvicorn.error")
app = FastAPI(openapi_url=None, docs_url=None, redoc_url=None)


def error_response(status, code, message):
    return JSONResponse({"error": {"code": code, "message": message}}, status_code=status)


class BodyLimit:
    def __init__(self, application):
        self.application = application

    async def __call__(self, scope, receive, send):
        received = 0

        async def limited_receive():
            nonlocal received
            message = await receive()
            received += len(message.get("body", b""))
            if received > MAX_BODY_BYTES:
                raise HTTPException(status_code=413, detail="The audit request exceeds the size limit.")
            return message

        await self.application(scope, limited_receive, send)


app.add_middleware(BodyLimit)


async def execute(mode, *frames):
    async with SLOTS:
        worker = await asyncio.create_subprocess_exec(
            sys.executable, str(WORKER), mode,
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            env={
                "LANG": "C.UTF-8",
                "OPENBLAS_NUM_THREADS": "1",
                "OMP_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
            },
        )
        try:
            payload = b"".join(piece for data in frames for piece in (FRAME.pack(len(data)), data))
            output, _ = await asyncio.wait_for(worker.communicate(payload), timeout=WORKER_TIMEOUT)
        except TimeoutError:
            return error_response(504, "timed_out", "The model job exceeded its execution time limit.")
        finally:
            if worker.returncode is None:
                try:
                    worker.kill()
                except ProcessLookupError:
                    pass
                await worker.wait()
        if worker.returncode == -signal.SIGXCPU:
            return error_response(504, "timed_out", "The model job exceeded its CPU time limit.")
        if worker.returncode:
            LOGGER.error("Auditor job exited with status %s", worker.returncode)
            return error_response(500, "auditor_worker_failed", "The isolated model worker stopped unexpectedly.")
        try:
            result = json.loads(output)
        except (UnicodeError, json.JSONDecodeError):
            return error_response(500, "auditor_worker_failed", "The isolated model worker returned an invalid response.")
        return JSONResponse(result, status_code=422 if "error" in result else 200)


async def read_file(form, name, *, optional=False):
    value = form.get(name)
    if optional and value is None:
        return b""
    if not isinstance(value, UploadFile):
        raise HTTPException(status_code=400, detail=f"Missing {name} file.")
    data = await value.read(MAX_FILE_BYTES + 1)
    if len(data) > MAX_FILE_BYTES:
        raise HTTPException(status_code=413, detail=f"The {name} file exceeds the size limit.")
    if not data:
        raise HTTPException(status_code=422, detail=f"The {name} file is empty.")
    return data


@app.exception_handler(HTTPException)
async def http_error(_request, error):
    code = {400: "invalid_request", 413: "file_too_large", 422: "invalid_audit"}.get(
        error.status_code, "invalid_request",
    )
    return error_response(error.status_code, code, error.detail)


@app.exception_handler(ClientDisconnect)
async def disconnected(_request, _error):
    return error_response(400, "disconnected", "The upload was interrupted.")


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/inspect")
async def inspect_endpoint(request: Request):
    data = bytearray()
    async for chunk in request.stream():
        data.extend(chunk)
        if len(data) > MAX_FILE_BYTES:
            return error_response(413, "file_too_large", "The ONNX file exceeds the size limit.")
    return await execute("inspect", data)


@app.post("/audit")
async def audit_endpoint(request: Request):
    async with request.form(max_files=3, max_fields=1, max_part_size=MAX_CONFIG_BYTES) as form:
        config = form.get("config")
        if not isinstance(config, str) or not config:
            raise HTTPException(status_code=400, detail="Provide the configuration as JSON text.")
        model = await read_file(form, "model")
        evaluation = await read_file(form, "evaluation")
        shifted = await read_file(form, "shifted", optional=True)
        return await execute("audit", model, config.encode("utf-8"), evaluation, shifted)
