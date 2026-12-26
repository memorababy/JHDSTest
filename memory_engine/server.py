"""HTTP endpoint for stateless SQL memory requests."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import Response
from starlette.concurrency import run_in_threadpool

from .config import MAX_SQL_BYTES
from .llm import LocalMemoryModel, ModelBusyError
from .stateless import build_multipart_response, process_request

logging.getLogger("uvicorn.access").disabled = True
try:
    import resource

    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
except (ImportError, OSError, ValueError):
    pass


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = LocalMemoryModel()
    try:
        yield
    finally:
        app.state.model.close()


app = FastAPI(
    title="Stateless Memory API",
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
    lifespan=lifespan,
)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/memory")
async def memory(request: Request) -> Response:
    content_length = request.headers.get("content-length")
    if content_length and int(content_length) > MAX_SQL_BYTES:
        raise HTTPException(status_code=413, detail="SQL upload is too large.")

    task = request.headers.get("x-memory-task", "")
    dialect = request.headers.get("x-sql-dialect")
    original_sql = await request.body()
    if len(original_sql) > MAX_SQL_BYTES:
        raise HTTPException(status_code=413, detail="SQL upload is too large.")

    try:
        sql_bytes, json_bytes, _request_id = await run_in_threadpool(
            process_request,
            original_sql,
            task,
            request.app.state.model,
            dialect,
        )
        boundary, body = build_multipart_response(sql_bytes, json_bytes)
    except ModelBusyError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Local model request failed.") from exc

    return Response(
        content=body,
        headers={
            "Content-Type": f'multipart/mixed; boundary="{boundary}"',
            "Cache-Control": "no-store, private",
            "Pragma": "no-cache",
            "X-Content-Type-Options": "nosniff",
        },
    )
