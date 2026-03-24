#!/usr/bin/env python3
"""
SAM3 Persistent Server — keeps the model warm in GPU memory.

Accepts parcel classification requests via HTTP, avoiding cold-start overhead
(~6s model load per subprocess). GPU inference is 6x+ faster than CPU when warm.

Supports CUDA (vast.ai / cloud GPUs), MPS (Apple Silicon), and CPU fallback.

Usage:
  python3 scripts/sam3-server.py [--port 8082] [--device auto] [--host 0.0.0.0]

Endpoints:
  POST /classify  — classify a parcel image (multipart form: image file + JSON params)
  GET  /health    — health check + model info
"""

from __future__ import annotations

import argparse, base64, json, os, sys, time

# Ensure scripts/ is on PYTHONPATH
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import torch
import uvicorn
from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import Optional

app = FastAPI(title="SAM3 Parcel Classification Server")

# ---------------------------------------------------------------------------
# API Key Auth (same pattern as SigLIP server)
# ---------------------------------------------------------------------------

SAM3_API_KEY = os.environ.get("SAM3_API_KEY")


@app.middleware("http")
async def check_api_key(request: Request, call_next):
    """Require Bearer token on all endpoints except /health. Disabled when SAM3_API_KEY is unset."""
    if SAM3_API_KEY and request.url.path != "/health":
        auth = request.headers.get("Authorization", "")
        if auth != f"Bearer {SAM3_API_KEY}":
            return JSONResponse(status_code=401, content={"detail": "Unauthorized"})
    return await call_next(request)


# ---------------------------------------------------------------------------
# Global state
# ---------------------------------------------------------------------------

_ready = False
_device = "cpu"
_model_load_time = 0.0


def init_model(device: str):
    """Pre-load SAM3 model + all dependencies so first request is fast."""
    global _ready, _device, _model_load_time

    _device = device
    t0 = time.perf_counter()

    import parcel_classify_core as pcc
    pcc.DEVICE = device

    if pcc.USE_SAM3:
        # Override the predictor loader to use the target device directly
        from ultralytics.models.sam import SAM3SemanticPredictor
        print(f"Loading SAM3 predictor ({device})...", end="", flush=True, file=sys.stderr)
        pcc._sam3_predictor = SAM3SemanticPredictor(overrides=dict(
            conf=0.25, task="segment", mode="predict", model=pcc.SAM_MODEL,
            device=device, save=False, verbose=False, imgsz=644,
        ))
        print(f" done", file=sys.stderr)

        # Warm up with a dummy inference to compile GPU kernels
        if device in ("mps", "cuda"):
            import numpy as np
            from PIL import Image
            import tempfile
            dummy = Image.fromarray(np.zeros((644, 644, 3), dtype=np.uint8))
            tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
            dummy.save(tmp.name)
            tmp.close()
            pcc._sam3_predictor.set_image(tmp.name)
            pcc._sam3_predictor(text=["building"])
            os.unlink(tmp.name)
            print(f"{device.upper()} warm-up complete", file=sys.stderr)
    else:
        pcc.load_sam()

    _model_load_time = time.perf_counter() - t0
    _ready = True
    print(f"Model ready on {device} in {_model_load_time:.1f}s", file=sys.stderr)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health")
def health():
    info = {
        "status": "ok" if _ready else "loading",
        "device": _device,
        "model_load_time_s": round(_model_load_time, 2),
    }
    if _device == "cuda" and torch.cuda.is_available():
        info["gpu_name"] = torch.cuda.get_device_name(0)
        info["gpu_memory_mb"] = round(torch.cuda.get_device_properties(0).total_memory / 1024 / 1024)
    return info


@app.post("/classify")
async def classify(
    image: UploadFile = File(...),
    m_per_pixel: float = Form(...),
    parcel_area_sqm: float = Form(0),
    yolo_name: str = Form(None),
):
    if not _ready:
        return JSONResponse({"status": "error", "error": "Model not ready"}, status_code=503)

    import tempfile
    from pathlib import Path

    # Write uploaded image to temp file
    tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
    try:
        content = await image.read()
        tmp.write(content)
        tmp.close()

        from parcel_classify_core import process_single_parcel
        result = process_single_parcel(
            image_path=tmp.name,
            m_per_pixel=m_per_pixel,
            parcel_area_sqm=parcel_area_sqm,
            yolo_name=yolo_name,
        )
        return JSONResponse(result)
    except Exception as e:
        import traceback
        return JSONResponse({
            "status": "error",
            "error": str(e),
            "trace": traceback.format_exc(),
        }, status_code=500)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


class ClassifyJsonRequest(BaseModel):
    """JSON request body for /classify-json (used by vast.ai serverless where payloads must be JSON)."""
    image_base64: str
    m_per_pixel: float
    parcel_area_sqm: float = 0
    yolo_name: Optional[str] = None


@app.post("/classify-json")
async def classify_json(req: ClassifyJsonRequest):
    """Same as /classify but accepts base64-encoded image in JSON body (for serverless proxies)."""
    if not _ready:
        return JSONResponse({"status": "error", "error": "Model not ready"}, status_code=503)

    import tempfile
    from pathlib import Path

    tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
    try:
        tmp.write(base64.b64decode(req.image_base64))
        tmp.close()

        from parcel_classify_core import process_single_parcel
        result = process_single_parcel(
            image_path=tmp.name,
            m_per_pixel=req.m_per_pixel,
            parcel_area_sqm=req.parcel_area_sqm,
            yolo_name=req.yolo_name,
        )
        return JSONResponse(result)
    except Exception as e:
        import traceback
        return JSONResponse({
            "status": "error",
            "error": str(e),
            "trace": traceback.format_exc(),
        }, status_code=500)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SAM3 persistent classification server")
    parser.add_argument("--port", type=int, default=8082, help="Port (default: 8082)")
    parser.add_argument("--host", type=str, default="0.0.0.0",
                        help="Bind address (default: 0.0.0.0 for remote access)")
    parser.add_argument("--device", type=str, default="auto",
                        help="Device: auto, cuda, mps, cpu (default: auto → cuda > mps > cpu)")
    args = parser.parse_args()

    device = args.device
    if device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"

    print(f"Initializing SAM3 on {device}...", file=sys.stderr)
    init_model(device)

    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
