# Facial Recognition Studio

A full-stack facial recognition system built from scratch using **PyTorch**, **OpenCV**, **FastAPI**, and a custom dark glassmorphic **HTML/CSS/JS** web interface. The application supports multi-photo identity enrollment (with photo count tracking), still-image verification, annotated video processing with live FPS metrics, and continuous real-time webcam recognition.

---

## Features

- **Custom Embedding Network (Trained from Scratch):** Lightweight `FaceEmbeddingNet` (`SiameseNetwork`) trained on the **LFW (Labeled Faces in the Wild)** dataset using **Triplet Loss (`margin=0.8`)**, **AdamW**, and **CosineAnnealingLR** over **50 epochs**.
- **Lighting Normalization:** Applies CLAHE on the LAB lightness channel to handle uneven lighting across uploaded photos, videos, and live webcam frames.
- **FastAPI Backend (`backend/main.py`):**
  - `GET /health` — Backend status, compute device (`CPU`/`CUDA`), calibrated threshold, and enrolled identity count.
  - `GET /gallery` — Lists enrolled identities along with the number of reference photos stored in `weights/gallery_meta.json`.
  - `POST /enroll` — Registers an identity from one or more reference photos (L2-normalized mean embedding).
  - `DELETE /gallery/{name}` — Removes an enrolled identity and its metadata.
  - `POST /predict/image` — Detects and recognizes faces in an uploaded image or live webcam frame.
  - `POST /predict/video` — Processes an uploaded video frame-by-frame with bounding boxes, live FPS overlay, and custom response headers (`X-Avg-FPS`, `X-Total-Frames`, `X-Matches`).
- **Dark Glassmorphic Web UI (`frontend/`):**
  - Fixed, single-screen, non-scrolling layout with an edge-to-edge custom background (`bg.png`) and translucent glass panels.
  - **Enrolled Directory** displaying each registered user with a photo count pill.
  - **Upload Image**, **Upload Video**, and **Continuous Live Webcam** tabs (automatic real-time prediction loop without manual frame clicks).

---

## Evaluation Results (Unseen LFW Identities)

Evaluated on **336 unseen test identities** across **1,200 pairs** (600 same / 600 different):

| Metric | Previous Run (`margin=0.5`) | Final Run (`margin=0.8`, 50 Epochs) |
| :--- | :---: | :---: |
| **ROC AUC** | `0.8039` | **`0.8648`** |
| **Accuracy** | `74.58%` | **`79.67%`** |
| **Optimal Threshold** | `1.0543` | **`0.9129`** |
| **FAR (False Accept Rate)** | `27.50%` | **`21.17%`** |
| **FRR (False Reject Rate)** | `23.33%` | **`19.50%`** |

### Generated Plots (`plots/`)
- `plots/training_curves.png` — Triplet loss & distance separation over 50 epochs
- `plots/roc_curve.png` — ROC curve on unseen test pairs
- `plots/distance_distributions.png` — Intra-person vs. inter-person Euclidean distance distributions
- `plots/tsne_embeddings.png` — t-SNE projection of learned face embeddings

---

## Project Structure

```text
facial-recognition-project/
├── backend/
│   └── main.py              # FastAPI server (enroll, image, video, gallery)
├── frontend/
│   ├── index.html           # Web UI structure
│   ├── style.css            # Dark glassmorphic no-scroll theme
│   ├── app.js               # API integration & continuous webcam loop
│   └── bg.png               # Custom background image
├── src/
│   ├── model.py             # FaceEmbeddingNet & SiameseNetwork
│   ├── dataset.py           # TripletLFWDataset loader
│   ├── loss.py              # TripletLoss
│   ├── train.py             # 50-epoch training script (AdamW + CosineAnnealingLR)
│   └── test.py              # Unseen-identity evaluation & threshold calibration
├── weights/
│   ├── model.pth            # Trained model weights
│   ├── config.json          # Model config & optimal threshold
│   ├── gallery.json         # Enrolled embeddings (ignored in git)
│   └── gallery_meta.json    # Enrolled photo counts per identity
├── plots/                   # Training and evaluation plots
├── .gitignore
└── README.md
```

---

## Quick Start

### 1. Activate Virtual Environment & Start the Backend
From the project root (`facial-recognition-project/`):

```cmd
venv\Scripts\activate
uvicorn backend.main:app --reload
```

The FastAPI server will run at `http://127.0.0.1:8000` and automatically load `weights/model.pth` and `weights/config.json`.

### 2. Open the Frontend
Open `frontend/index.html` directly in Chrome or Edge.
- Verify the top-right status badge reads **`Online • Thresh: 0.9129 • CPU`** (or `CUDA` if running on a GPU).
- Enroll each person using **3–5 clear, front-facing photos** for stable averaged embeddings.
- Switch between **Upload Image**, **Upload Video**, and **Live Webcam** (clicking **Start Camera** runs continuous real-time recognition automatically).

---

## Re-Training & Evaluation (Optional)

```cmd
python src/train.py
python src/test.py
```

Running `src/test.py` evaluates the unseen test split, regenerates all plots in `plots/`, and automatically updates `weights/config.json` with the optimal threshold.

---

## API Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Returns backend status, device, threshold, and gallery count. |
| `GET` | `/gallery` | Returns enrolled identity names and photo counts. |
| `POST` | `/enroll` | Multipart form (`name`, `files[]`) to enroll an identity. |
| `DELETE` | `/gallery/{name}` | Deletes an identity and its photo count metadata. |
| `POST` | `/predict/image` | Detects and identifies faces in an uploaded image/frame. |
| `POST` | `/predict/video` | Returns an annotated video with `X-Avg-FPS`, `X-Total-Frames`, and `X-Matches` headers. |

---

## Known Limitations

- **Expression & Pose Sensitivity:** Because the lightweight CNN is trained from scratch on LFW (mostly neutral or smiling, near-frontal faces), extreme facial expressions or steep head angles can shift embeddings away from neutral enrolled photos.