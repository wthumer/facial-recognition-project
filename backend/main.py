import io
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from PIL import Image
from torchvision import transforms

# Allow importing FaceEmbeddingNet from src/model.py
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR / "src"))
from model import FaceEmbeddingNet

WEIGHTS_PATH = ROOT_DIR / "weights" / "model.pth"
CONFIG_PATH = ROOT_DIR / "weights" / "config.json"
GALLERY_PATH = ROOT_DIR / "weights" / "gallery.json"
GALLERY_META_PATH = ROOT_DIR / "weights" / "gallery_meta.json"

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
gallery_meta: Dict[str, int] = {}


def load_gallery():
    global gallery, gallery_meta
    if GALLERY_PATH.exists():
        with open(GALLERY_PATH, "r") as f:
            gallery = json.load(f)
    else:
        gallery = {}

    if GALLERY_META_PATH.exists():
        with open(GALLERY_META_PATH, "r") as f:
            gallery_meta = json.load(f)
    else:
        gallery_meta = {}


def save_gallery():
    GALLERY_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(GALLERY_PATH, "w") as f:
        json.dump(gallery, f, indent=2)
    with open(GALLERY_META_PATH, "w") as f:
        json.dump(gallery_meta, f, indent=2)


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
    print(
        f"Loaded model on {device} | Threshold: {config.get('threshold', 0.9129)} | Gallery: {len(gallery)} identities"
    )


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
    threshold = float(config.get("threshold", 0.9129))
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


def normalize_lighting(face_rgb: np.ndarray) -> np.ndarray:
    """Normalizes uneven lighting using CLAHE on the L (lightness) channel."""
    lab = cv2.cvtColor(face_rgb, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    lab = cv2.merge((l, a, b))
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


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
    identities = sorted(gallery.keys())
    return {
        "identities": identities,
        "count": len(identities),
        "photo_counts": {name: int(gallery_meta.get(name, 1)) for name in identities},
    }


@app.delete("/gallery/{name}")
def delete_identity(name: str):
    if name not in gallery:
        raise HTTPException(status_code=404, detail=f"Identity '{name}' not found.")
    del gallery[name]
    gallery_meta.pop(name, None)
    save_gallery()
    return {"message": f"Deleted '{name}'", "remaining": len(gallery)}


@app.post("/enroll")
async def enroll_face(name: str = Form(...), files: List[UploadFile] = File(...)):
    if not files:
        raise HTTPException(status_code=400, detail="Please upload at least one image.")

    embeddings = []
    for file in files:
        file_bytes = await file.read()
        img_rgb = read_image_rgb(file_bytes)
        faces = detect_faces(img_rgb)

        if len(faces) == 0:
            face_crop = img_rgb
        else:
            x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
            face_crop = img_rgb[y : y + h, x : x + w]

        face_crop = normalize_lighting(face_crop)
        emb = get_embedding(face_crop)
        embeddings.append(emb)

    # Average all embeddings and L2-normalize so it stays on the unit hypersphere
    mean_emb = np.mean(embeddings, axis=0)
    norm = np.linalg.norm(mean_emb)
    if norm > 0:
        mean_emb = mean_emb / norm

    clean_name = name.strip()
    gallery[clean_name] = mean_emb.tolist()
    gallery_meta[clean_name] = len(embeddings)
    save_gallery()

    return {
        "message": f"Enrolled '{clean_name}' using {len(embeddings)} photo(s).",
        "photos_used": len(embeddings),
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
        face_crop = normalize_lighting(face_crop)
        emb = get_embedding(face_crop)
        name, dist = match_embedding(emb)
        results.append({
            "name": name,
            "distance": dist,
            "threshold": float(config.get("threshold", 0.9129)),
            "bbox": [int(x), int(y), int(w), int(h)],
        })

    return {
        "faces_detected": len(results),
        "predictions": results,
    }


@app.post("/predict/video")
async def predict_video(
    file: UploadFile = File(...),
    frame_skip: int = Form(2),
):
    frame_skip = max(1, min(frame_skip, 10))
    suffix = os.path.splitext(file.filename)[1] or ".mp4"
    temp_in = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    temp_out_path = temp_in.name.replace(suffix, "_annotated.webm")

    try:
        shutil.copyfileobj(file.file, temp_in)
        temp_in.close()

        cap = cv2.VideoCapture(temp_in.name)
        if not cap.isOpened():
            raise HTTPException(
                status_code=400, detail="Could not open uploaded video file."
            )

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        in_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

        # VP80 (.webm) plays natively in Chrome/Edge without extra H.264 installs
        fourcc = cv2.VideoWriter_fourcc(*"VP80")
        out = cv2.VideoWriter(temp_out_path, fourcc, in_fps, (width, height))

        frame_count = 0
        total_time = 0.0
        matches_found = set()
        last_results = []  # Cached boxes for skipped frames

        while True:
            ret, frame_bgr = cap.read()
            if not ret:
                break

            t_start = time.perf_counter()

            # Run detection + embedding only on every Nth frame
            if frame_count % frame_skip == 0:
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                faces = detect_faces(frame_rgb)

                current_results = []
                for (x, y, w, h) in faces:
                    face_crop = frame_rgb[y : y + h, x : x + w]
                    face_crop = normalize_lighting(face_crop)
                    emb = get_embedding(face_crop)
                    name, dist = match_embedding(emb)
                    if name != "Unknown":
                        matches_found.add(name)
                    current_results.append((x, y, w, h, name, dist))

                last_results = current_results

            # Draw cached/fresh boxes so skipped frames stay smooth
            for (x, y, w, h, name, dist) in last_results:
                color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
                dist_str = f"{dist:.2f}" if dist is not None else "N/A"
                label = f"{name} ({dist_str})"

                cv2.rectangle(frame_bgr, (x, y), (x + w, y + h), color, 2)
                cv2.putText(
                    frame_bgr,
                    label,
                    (x, max(20, y - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color,
                    2,
                )

            t_elapsed = time.perf_counter() - t_start
            total_time += t_elapsed
            frame_count += 1
            curr_fps = 1.0 / max(t_elapsed, 1e-6)

            cv2.putText(
                frame_bgr,
                f"FPS: {curr_fps:.1f} (skip={frame_skip})",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 0),
                2,
            )

            out.write(frame_bgr)

        cap.release()
        out.release()

        avg_fps = frame_count / max(total_time, 1e-6)

        return FileResponse(
            temp_out_path,
            media_type="video/webm",
            filename="recognized_output.webm",
            headers={
                "X-Avg-FPS": f"{avg_fps:.2f}",
                "X-Total-Frames": str(frame_count),
                "X-Frame-Skip": str(frame_skip),
                "X-Matches": ",".join(sorted(matches_found)) or "None",
                "Access-Control-Expose-Headers": "X-Avg-FPS, X-Total-Frames, X-Frame-Skip, X-Matches",
            },
        )
    finally:
        if os.path.exists(temp_in.name):
            os.remove(temp_in.name)