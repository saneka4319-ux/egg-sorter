import io
import math
import os
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from PIL import Image, UnidentifiedImageError
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_FILE = BASE_DIR / "frontend" / "index.html"

DEFAULT_MODEL_CANDIDATES = [
    BASE_DIR / "training" / "runs" / "eggs_v1" / "weights" / "best.pt",
    BASE_DIR / "runs" / "detect" / "training" / "runs" / "eggs_v1" / "weights" / "best.pt",
    BASE_DIR / "yolo26n.pt",
]


def resolve_model_path() -> Path:
    env_path = os.getenv("EGG_MODEL_PATH")
    if env_path:
        return Path(env_path)
    for candidate in DEFAULT_MODEL_CANDIDATES:
        if candidate.exists():
            return candidate
    return DEFAULT_MODEL_CANDIDATES[0]


MODEL_PATH = resolve_model_path()
EXPECTED_ROWS = int(os.getenv("EGG_CARTON_ROWS", "0"))
EXPECTED_COLS = int(os.getenv("EGG_CARTON_COLS", "0"))
PX_PER_CM = float(os.getenv("EGG_PX_PER_CM", "10.0"))

app = FastAPI(title="Egg Carton Inspector API", version="0.2.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

model = YOLO(str(MODEL_PATH)) if MODEL_PATH.exists() else None


def estimate_volume_cm3(width_px: float, height_px: float, px_per_cm: float) -> float:
    if px_per_cm <= 0:
        return 0.0
    a = (width_px / px_per_cm) / 2.0
    b = (height_px / px_per_cm) / 2.0
    c = min(a, b)
    return (4.0 / 3.0) * math.pi * a * b * c


def cluster_1d(values: list[float], tolerance: float) -> list[float]:
    if not values:
        return []
    ordered = sorted(values)
    clusters = [[ordered[0]]]
    for v in ordered[1:]:
        if abs(v - np.mean(clusters[-1])) <= tolerance:
            clusters[-1].append(v)
        else:
            clusters.append([v])
    return [float(np.mean(c)) for c in clusters]


def find_empty_cells(detections: list[dict]) -> dict:
    if len(detections) < 2:
        return {
            "grid_rows": 0,
            "grid_cols": 0,
            "expected_total": len(detections),
            "missing_count": 0,
            "empty_cells": [],
        }

    centers_x = [(d["bbox"][0] + d["bbox"][2]) / 2.0 for d in detections]
    centers_y = [(d["bbox"][1] + d["bbox"][3]) / 2.0 for d in detections]
    widths = [d["width_px"] for d in detections]
    heights = [d["height_px"] for d in detections]

    median_w = float(np.median(widths))
    median_h = float(np.median(heights))

    col_centers = cluster_1d(centers_x, tolerance=max(15.0, median_w * 0.55))
    row_centers = cluster_1d(centers_y, tolerance=max(15.0, median_h * 0.55))

    if EXPECTED_COLS > len(col_centers) and len(col_centers) >= 2:
        step_x = (col_centers[-1] - col_centers[0]) / (len(col_centers) - 1)
        col_centers = [col_centers[0] + i * step_x for i in range(EXPECTED_COLS)]

    if EXPECTED_ROWS > len(row_centers) and len(row_centers) >= 2:
        step_y = (row_centers[-1] - row_centers[0]) / (len(row_centers) - 1)
        row_centers = [row_centers[0] + i * step_y for i in range(EXPECTED_ROWS)]

    occupied = set()
    for cx, cy in zip(centers_x, centers_y):
        r_idx = int(np.argmin([abs(cy - ry) for ry in row_centers]))
        c_idx = int(np.argmin([abs(cx - rx) for rx in col_centers]))
        occupied.add((r_idx, c_idx))

    empty_cells = []
    half_w = median_w * 0.45
    half_h = median_h * 0.45

    for r_idx, ry in enumerate(row_centers):
        for c_idx, rx in enumerate(col_centers):
            if (r_idx, c_idx) not in occupied:
                empty_cells.append(
                    {
                        "row": r_idx + 1,
                        "col": c_idx + 1,
                        "bbox": [
                            round(rx - half_w, 1),
                            round(ry - half_h, 1),
                            round(rx + half_w, 1),
                            round(ry + half_h, 1),
                        ],
                    }
                )

    rows = len(row_centers)
    cols = len(col_centers)
    return {
        "grid_rows": rows,
        "grid_cols": cols,
        "expected_total": rows * cols,
        "missing_count": len(empty_cells),
        "empty_cells": empty_cells,
    }


@app.get("/")
def index() -> FileResponse:
    if not FRONTEND_FILE.exists():
        raise HTTPException(status_code=404, detail="Frontend not found")
    return FileResponse(FRONTEND_FILE)


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "model_path": str(MODEL_PATH),
        "px_per_cm": PX_PER_CM,
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)) -> dict:
    if model is None:
        raise HTTPException(status_code=500, detail=f"Model not found: {MODEL_PATH}")

    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Empty file")

    try:
        image = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    except UnidentifiedImageError as exc:
        raise HTTPException(status_code=400, detail="Invalid image") from exc

    results = model.predict(image, verbose=False)
    detections = []

    if results and results[0].boxes is not None:
        names = results[0].names
        for idx, box in enumerate(results[0].boxes, start=1):
            x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
            conf = float(box.conf[0].item())
            cls_id = int(box.cls[0].item())
            label = names.get(cls_id, str(cls_id)) if isinstance(names, dict) else str(cls_id)

            width_px = max(0.0, x2 - x1)
            height_px = max(0.0, y2 - y1)
            volume_cm3 = estimate_volume_cm3(width_px, height_px, PX_PER_CM)

            detections.append(
                {
                    "id": idx,
                    "label": label,
                    "confidence": round(conf, 3),
                    "bbox": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                    "width_px": round(width_px, 1),
                    "height_px": round(height_px, 1),
                    "volume_cm3": round(volume_cm3, 1),
                }
            )

    grid_info = find_empty_cells(detections)
    total_volume = round(sum(d["volume_cm3"] for d in detections), 1)

    return {
        "image_size": {"width": image.width, "height": image.height},
        "px_per_cm": PX_PER_CM,
        "eggs_count": len(detections),
        "total_volume_cm3": total_volume,
        "detections": detections,
        **grid_info,
    }