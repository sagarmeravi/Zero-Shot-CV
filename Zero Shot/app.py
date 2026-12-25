"""FastAPI server for the shelf zero-shot detector.

Run with:
    .venv/bin/python app.py
"""

from __future__ import annotations

import asyncio
import io
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError

from detector import ShelfDetector, clean_label

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
MAX_UPLOAD_BYTES = 25 * 1024 * 1024

detector = ShelfDetector()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    await asyncio.to_thread(detector.load)
    yield


app = FastAPI(title="Shelf Zero-Shot Detector", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
async def health() -> dict:
    detail = detector.status
    if detector.error:
        detail = f"{detector.status}: {detector.error}"
    return {
        "ready": detector.ready,
        "detail": detail,
        "device": detector.device,
        "product_model": detector.product_backend,
    }


async def read_image(upload: UploadFile, field: str) -> Image.Image:
    data = await upload.read()
    if not data:
        raise HTTPException(status_code=400, detail=f"The {field} image is empty.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail=f"The {field} image is larger than 25 MB.")
    try:
        img = Image.open(io.BytesIO(data))
        img = ImageOps.exif_transpose(img)
        return img.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError):
        raise HTTPException(status_code=400, detail=f"The {field} file is not a valid image.")


def require_ready() -> None:
    if not detector.ready:
        raise HTTPException(
            status_code=503, detail="The model is still loading. Try again in a moment."
        )


@app.post("/api/analyze")
async def analyze(product: UploadFile = File(...)) -> dict:
    """Caption a product reference image and return a short product name."""
    require_ready()
    img = await read_image(product, "product")
    try:
        label, caption = await asyncio.to_thread(detector.identify, img)
    except Exception:
        raise HTTPException(status_code=500, detail="Could not analyze the product image.")
    if not label:
        raise HTTPException(
            status_code=500, detail="Could not name the product in this image."
        )
    return {"caption": caption, "label": label}


@app.post("/api/detect")
async def detect(
    shelf: UploadFile = File(...),
    product: UploadFile | None = File(None),
    prompt: str = Form(""),
    threshold: float = Form(0.28),
) -> dict:
    """Detect the product in the shelf image and return annotated boxes."""
    require_ready()
    shelf_img = await read_image(shelf, "shelf")

    label = clean_label(prompt)
    caption = None
    source = "text"

    if not label and product is not None and product.filename:
        product_img = await read_image(product, "product")
        try:
            label, caption = await asyncio.to_thread(detector.identify, product_img)
        except Exception:
            raise HTTPException(status_code=500, detail="Could not analyze the product image.")
        source = "image"

    if not label:
        raise HTTPException(
            status_code=400,
            detail="Upload a product image or type a product name to search for.",
        )

    threshold = min(max(float(threshold), 0.01), 0.99)
    started = time.perf_counter()
    try:
        detections = await asyncio.to_thread(detector.detect, shelf_img, label, threshold)
    except Exception:
        raise HTTPException(status_code=500, detail="Detection failed on this image.")
    elapsed_ms = int((time.perf_counter() - started) * 1000)

    return {
        "product": {"label": label, "source": source, "caption": caption},
        "detections": detections,
        "elapsed_ms": elapsed_ms,
        "image_size": list(shelf_img.size),
        "threshold": threshold,
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="127.0.0.1", port=8000, log_level="info")
