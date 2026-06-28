"""FastAPI application: streaming generation API + static frontend."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import AsyncIterator

from fastapi import FastAPI, File, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from config import HOST, PORT
from pipeline import run_batch
from providers import build_providers, provider_status

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
FRONTEND_DIR = ROOT / "frontend"
SAMPLES_DIR = FRONTEND_DIR / "samples"

app = FastAPI(title="batch-creative", version="1.0.0")

if SAMPLES_DIR.is_dir():
    app.mount("/samples", StaticFiles(directory=str(SAMPLES_DIR)), name="samples")


@app.get("/health")
async def health():
    providers = provider_status()
    return {
        "status": "ok",
        "providers": providers,
        "configured": any(providers.values()),
    }


@app.post("/generate")
async def generate(
    products: list[UploadFile] = File(...),
    references: list[UploadFile] | None = File(None),
):
    product_bytes: list[bytes] = []
    for f in products:
        product_bytes.append(await f.read())

    ref_bytes: list[bytes] = []
    for f in (references or [])[:2]:
        ref_bytes.append(await f.read())

    async def event_stream() -> AsyncIterator[bytes]:
        try:
            async for event in run_batch(product_bytes, ref_bytes):
                line = json.dumps(event, ensure_ascii=False) + "\n"
                yield line.encode("utf-8")
        except Exception as exc:
            logger.exception("Stream error")
            fatal = json.dumps({"type": "fatal", "error": str(exc)}) + "\n"
            yield fatal.encode("utf-8")

    return StreamingResponse(
        event_stream(),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/")
async def index():
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.is_file():
        return {"error": "frontend/index.html not found"}
    return FileResponse(index_path, media_type="text/html")


if __name__ == "__main__":
    import uvicorn

    print(f"Starting batch-creative on http://{HOST}:{PORT}")
    print(f"Providers: {provider_status()}")
    uvicorn.run("app:app", host=HOST, port=PORT, reload=False)
