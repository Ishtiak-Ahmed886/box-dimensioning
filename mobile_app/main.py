"""
FastAPI backend for Box Dimensioning Mobile PWA.
Accepts video upload from mobile, runs the pipeline, returns JSON + 3D wireframe.
"""

import logging
import os
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

from fastapi import FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

# Make sure parent project is importable
sys.path.insert(0, str(Path(__file__).parent.parent))

logger = logging.getLogger("box_dimensioning.api")

MAX_UPLOAD_BYTES = int(os.environ.get("BOX_DIM_MAX_UPLOAD_MB", "50")) * 1024 * 1024
ALLOWED_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
API_KEY = os.environ.get("BOX_DIM_API_KEY", "").strip()
ALLOWED_ORIGINS = [
    o.strip()
    for o in os.environ.get("BOX_DIM_ALLOWED_ORIGINS", "http://localhost:8000,http://127.0.0.1:8000,http://localhost:8501").split(",")
    if o.strip()
]

# Simple per-IP sliding-window rate limiter (requests per minute)
_RATE_LIMIT_RPM = int(os.environ.get("BOX_DIM_RATE_LIMIT_RPM", "30"))
_REQUEST_LOG: dict[str, list[float]] = defaultdict(list)

app = FastAPI(title="Box Dimensioning API", version="2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "X-API-Key"],
)

# Serve PWA static files (HTML, JS, icons, manifest)
static_dir = Path(__file__).parent / "static"
static_dir.mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory=static_dir), name="static")


def _check_rate_limit(client_ip: str) -> None:
    now = time.time()
    recent = [t for t in _REQUEST_LOG[client_ip] if now - t < 60.0]
    if len(recent) >= _RATE_LIMIT_RPM:
        _REQUEST_LOG[client_ip] = recent
        raise HTTPException(status_code=429, detail="Rate limit exceeded. Try again shortly.")
    recent.append(now)
    _REQUEST_LOG[client_ip] = recent


@app.get("/")
async def serve_pwa():
    """Serve the main PWA shell."""
    index = Path(__file__).parent / "static" / "index.html"
    return FileResponse(index)


@app.get("/manifest.json")
async def manifest():
    return JSONResponse({
        "name": "Box Dimensioner",
        "short_name": "BoxDim",
        "description": "Measure any box with your phone camera",
        "start_url": "/",
        "display": "standalone",
        "background_color": "#0f172a",
        "theme_color": "#6366f1",
        "orientation": "portrait",
        "icons": [
            {"src": "/static/icon-192.png", "sizes": "192x192", "type": "image/png"},
            {"src": "/static/icon-512.png", "sizes": "512x512", "type": "image/png"},
        ],
    })


@app.post("/api/measure")
async def measure_box(
    request: Request,
    video: UploadFile = File(...),
    phone_make: str = Form(default=""),
    phone_model: str = Form(default=""),
    scale_ref: str = Form(default="none"),
    x_api_key: str | None = Header(default=None),
):
    """Receive a video file from mobile and return measurements safely."""
    if API_KEY and x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing API key.")

    client_ip = request.client.host if request.client else "unknown"
    _check_rate_limit(client_ip)

    suffix = Path(video.filename or "").suffix.lower() or ".mp4"
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Unsupported video format.")

    tmp_path = None
    total_bytes = 0
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp_path = tmp.name
            while True:
                chunk = await video.read(1024 * 1024)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > MAX_UPLOAD_BYTES:
                    raise HTTPException(status_code=413, detail="Uploaded video exceeds maximum size limit.")
                tmp.write(chunk)

        if total_bytes == 0:
            raise HTTPException(status_code=400, detail="Uploaded video file is empty.")

        from box_dimensioning.pipeline.custom_video_processor import process_custom_mobile_video

        # Run CPU-heavy OpenCV/YOLO inference in a worker thread so the async event loop stays responsive
        result = await run_in_threadpool(
            process_custom_mobile_video,
            video_path=tmp_path,
            phone_make=phone_make or None,
            phone_model=phone_model or None,
            scale_reference=scale_ref if scale_ref != "none" else None,
            use_deep_detector=True,
        )

        dims = result.get("dimensions_cm", {}) or {}
        length_cm = result.get("length_cm", dims.get("length"))
        width_cm = result.get("width_cm", dims.get("width"))
        height_cm = result.get("height_cm", dims.get("height"))
        volume_cm3 = result.get("volume_cm3")
        if volume_cm3 is None and all(v is not None for v in (length_cm, width_cm, height_cm)):
            volume_cm3 = round(float(length_cm) * float(width_cm) * float(height_cm), 1)
        selected_frames = result.get("selected_frames", [])
        quality_flags = result.get("quality_flags", {}) or {}

        return JSONResponse({
            "success": result.get("status", "ACCEPTED") == "ACCEPTED",
            "length_cm": length_cm,
            "width_cm": width_cm,
            "height_cm": height_cm,
            "volume_cm3": volume_cm3,
            "volumetric_weight_kg": result.get("volumetric_weight_kg"),
            "confidence": result.get("confidence", 0.0 if quality_flags.get("is_blurry") else 0.85),
            "method": result.get("method", "unknown"),
            "scale_source": (result.get("scale_anchor") or {}).get("reference_object", result.get("scale_source", "unknown")),
            "frames_used": result.get("frames_used", len(selected_frames)),
            "wireframe_data": result.get("wireframe_data"),
        })

    except HTTPException:
        raise
    except Exception:
        logger.exception("Failed to process uploaded video")
        raise HTTPException(status_code=500, detail="Internal processing error while measuring video.")
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


@app.get("/api/health")
async def health():
    return {"status": "ok", "version": "2.0"}
