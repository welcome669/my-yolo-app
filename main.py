# main.py
import os
import io
import base64
import logging
from fastapi import FastAPI, File, UploadFile, HTTPException
from pydantic import BaseModel
import numpy as np
import cv2
from ultralytics import YOLO

# Optional helpers for downloading
import requests
try:
    from huggingface_hub import hf_hub_download
except Exception:
    hf_hub_download = None

MODEL_LOCAL = os.getenv("MODEL_PATH", "model.pt")
MODEL_URL = os.getenv("MODEL_URL")        # Example: direct https URL or Drive direct link
HF_REPO = os.getenv("HF_REPO")            # Example: "username/repo-name" if using HF Hub
HF_FILENAME = os.getenv("HF_FILENAME", "model.pt")

app = FastAPI()
logger = logging.getLogger("uvicorn.error")
model = None

def download_file(url, dst_path):
    logger.info(f"Downloading model from {url} -> {dst_path}")
    with requests.get(url, stream=True) as r:
        r.raise_for_status()
        with open(dst_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
    logger.info("Download finished.")

@app.on_event("startup")
def load_model():
    global model
    # If model missing, try HF then URL
    if not os.path.exists(MODEL_LOCAL):
        if HF_REPO and hf_hub_download is not None:
            logger.info("Trying to download model from Hugging Face hub...")
            try:
                path = hf_hub_download(repo_id=HF_REPO, filename=HF_FILENAME)
                os.replace(path, MODEL_LOCAL)
                logger.info("Model downloaded from HF Hub.")
            except Exception as e:
                logger.error("HF download failed: %s", e)
        elif MODEL_URL:
            try:
                download_file(MODEL_URL, MODEL_LOCAL)
            except Exception as e:
                logger.error("MODEL_URL download failed: %s", e)

    if not os.path.exists(MODEL_LOCAL):
        raise RuntimeError(f"Model not found at {MODEL_LOCAL}. Set MODEL_URL or HF_REPO or include model.pt in repo.")

    logger.info(f"Loading model from {MODEL_LOCAL} (this may take a few seconds)...")
    model = YOLO(MODEL_LOCAL)
    logger.info("Model loaded.")

@app.post("/predict")
async def predict(file: UploadFile = File(...), conf: float = 0.25, imgsz: int = 640):
    """
    Send multipart/form-data with field 'file' (image).
    Returns JSON: { boxes: [...], image_base64: "<jpeg base64>" }
    """
    if not model:
        raise HTTPException(status_code=503, detail="Model not loaded yet")

    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)  # BGR

    if img is None:
        raise HTTPException(status_code=400, detail="Invalid image")

    # Run inference
    results = model.predict(source=img, imgsz=imgsz, conf=conf, device="cpu")  # change device if you have GPU
    r = results[0].cpu()

    boxes = []
    if hasattr(r, "boxes") and r.boxes is not None and len(r.boxes) > 0:
        xyxy = r.boxes.xyxy.numpy()   # (N,4)
        confs = r.boxes.conf.numpy()
        cls = r.boxes.cls.numpy()
        for b, c, cl in zip(xyxy, confs, cls):
            boxes.append({
                "xmin": float(b[0]), "ymin": float(b[1]), "xmax": float(b[2]), "ymax": float(b[3]),
                "confidence": float(c), "class": int(cl)
            })

    # annotated image
    annotated = r.plot()  # returns numpy image (BGR)
    _, img_encoded = cv2.imencode(".jpg", annotated)
    img_b64 = base64.b64encode(img_encoded.tobytes()).decode("utf-8")

    return {"boxes": boxes, "image_base64": img_b64}
