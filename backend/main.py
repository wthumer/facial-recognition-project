import io
import json
import os
import sys
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from torchvision import transforms

# Allow importing FaceEmbeddingNet from src/model.py
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR / "src"))
from model import FaceEmbeddingNet

WEIGHTS_PATH = ROOT_DIR / "weights" / "model.pth"
CONFIG_PATH = ROOT_DIR / "weights" / "config.json"
GALLERY_PATH = ROOT_DIR / "weights" / "gallery.json"

app = FastAPI(title="Facial Recognition API", version="1.0.0")

# Allow frontend (HTML/JS) running in the browser to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Global state loaded once at startup ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = None
config = {}
transform = None
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)
gallery: Dict[str, List[float]] = {}


def load_gallery():
    global gallery
    if GALLERY_PATH.exists():
        with open(GALLERY_PATH, "r") as f:
            gallery = json.load(f)
    else:
        gallery = {}


def save_gallery():
    GALLERY_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(GALLERY_PATH, "w") as f:
        json.dump(gallery, f, indent=2)


@app.on_event("startup")
def startup_event():
    global model, config, transform
    if not CONFIG_PATH.exists() or not WEIGHTS_PATH.exists():
        raise RuntimeError(
            "Model weights or config.json not found in weights/. Run train.py and test.py first."
        )

    with open(CONFIG_PATH, "r") as f:
        config = json.load(f)

    model = FaceEmbeddingNet(embedding_dim=config["embedding_dim"]).to(device)
    model.load_state_dict(
        torch.load(WEIGHTS_PATH, map_location=device, weights_only=True)
    )
    model.eval()

    transform = transforms.Compose([
        transforms.Resize((config["img_size"], config["img_size"])),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=config.get("normalize_mean", [0.5, 0.5, 0.5]),
            std=config.get("normalize_std", [0.5, 0.5, 0.5]),
        ),
    ])

    load_gallery()
    print(f"Loaded model on {device} | Threshold: {config.get('threshold', 1.0)} | Gallery: {len(gallery)} identities")


def read_image_rgb(file_bytes: bytes) -> np.ndarray:
    img = Image.open(io.BytesIO(file_bytes)).convert("RGB")
    return np.array(img)


def detect_faces(img_rgb: np.ndarray):
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40)
    )
    return faces


@torch.no_grad()
def get_embedding(face_rgb: np.ndarray) -> np.ndarray:
    pil_img = Image.fromarray(face_rgb)
    tensor = transform(pil_img).unsqueeze(0).to(device)
    emb = model(tensor)
    return emb.squeeze(0).cpu().numpy()


def match_embedding(emb: np.ndarray):
    threshold = float(config.get("threshold", 1.121))
    if not gallery:
        return "Unknown", None

    best_name = "Unknown"
    best_dist = float("inf")
    for name, ref_list in gallery.items():
        ref_emb = np.array(ref_list, dtype=np.float32)
        dist = float(np.linalg.norm(emb - ref_emb))
        if dist < best_dist:
            best_dist = dist
            best_name = name

    if best_dist <= threshold:
        return best_name, round(best_dist, 4)
    return "Unknown", round(best_dist, 4)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "device": str(device),
        "threshold": config.get("threshold"),
        "enrolled_identities": len(gallery),
    }


@app.get("/gallery")
def list_gallery():
    return {"identities": sorted(gallery.keys()), "count": len(gallery)}


@app.delete("/gallery/{name}")
def delete_identity(name: str):
    if name not in gallery:
        raise HTTPException(status_code=404, detail=f"Identity '{name}' not found.")
    del gallery[name]
    save_gallery()
    return {"message": f"Deleted '{name}'", "remaining": len(gallery)}


@app.post("/enroll")
async def enroll_face(name: str = Form(...), file: UploadFile = File(...)):
    file_bytes = await file.read()
    img_rgb = read_image_rgb(file_bytes)
    faces = detect_faces(img_rgb)

    if len(faces) == 0:
        # Fallback: use the whole image if Haar cascade misses a tight crop
        face_crop = img_rgb
        used_box = None
    else:
        # Pick the largest detected face
        x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
        face_crop = img_rgb[y : y + h, x : x + w]
        used_box = [int(x), int(y), int(w), int(h)]

    emb = get_embedding(face_crop)
    gallery[name.strip()] = emb.tolist()
    save_gallery()

    return {
        "message": f"Enrolled '{name.strip()}' successfully.",
        "bbox": used_box,
        "total_enrolled": len(gallery),
    }


@app.post("/predict/image")
async def predict_image(file: UploadFile = File(...)):
    file_bytes = await file.read()
    img_rgb = read_image_rgb(file_bytes)
    faces = detect_faces(img_rgb)

    results = []
    for (x, y, w, h) in faces:
        face_crop = img_rgb[y : y + h, x : x + w]
        emb = get_embedding(face_crop)
        name, dist = match_embedding(emb)
        results.append({
            "name": name,
            "distance": dist,
            "threshold": float(config.get("threshold", 1.121)),
            "bbox": [int(x), int(y), int(w), int(h)],
        })

    return {
        "faces_detected": len(results),
        "predictions": results,
    }