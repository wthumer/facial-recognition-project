# Facial Recognition System on LFW

A face recognition pipeline built with PyTorch, OpenCV and FastAPI. A custom residual CNN, trained from scratch with triplet loss, maps each face to a 128-dimensional L2-normalised embedding. The web app recognises faces in images, video files and a live webcam, and lets you enrol new people.

## Folder structure

```text
backend/main.py        FastAPI server
frontend/              index.html, app.js, style.css
src/explore_lfw.py     Dataset exploration and plots
src/split_data.py      Person-disjoint train/test split
src/dataset.py         Triplet dataset, image dataset and P×K sampler
src/mining.py          Easy, semi-hard and hard triplet mining
src/compare_mining.py  Mining category comparison on a trained model
src/model.py           Embedding network
src/loss.py            Triplet loss
src/train.py           Training
src/test.py            Verification and identification tests
src/plot_examples.py   Correct and wrong examples
splits/                Train and test split files
weights/               model.pth, config.json, gallery files
plots/                 Result plots
```

## Installation

Run all commands from the project root (Windows):

```cmd
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## Dataset

Download the LFW "deepfunneled" images and place the person folders here (not included in the repository):

```text
data/lfw-deepfunneled/lfw-deepfunneled/<Person_Name>/<image>.jpg
```

Then explore and split the data:

```cmd
python src/explore_lfw.py
python src/split_data.py
```

People with at least 2 images are split 80/20 by identity: 1344 for training and 336 for testing, with no overlap.

## Training

```cmd
python src/train.py
```

The current `train.py` uses semi-hard mining and saves to `weights_v2/`. It was run on a Google Colab T4 GPU. The submitted model in `weights/` comes from the earlier version of the script, which used random triplets (see the Git history).

Submitted model: margin 0.8, 50 epochs, AdamW, cosine learning rate schedule, 128×128 input.

## Testing

```cmd
python src/test.py
python src/compare_mining.py
python src/plot_examples.py
```

`test.py` loads `weights/`, rewrites the plots and saves the verification threshold to `weights/config.json`.

## Running the app

```cmd
uvicorn backend.main:app --reload
```

Then open `frontend/index.html` in Chrome or Edge. Enrol each person with 3–5 clear, front-facing photos.

## Results

### Verification (336 unseen identities, 1200 pairs)

| Margin 0.5 run | Submitted model (margin 0.8) |
|---|---|
| AUC 0.8039 | AUC 0.8648 |
| Accuracy 74.58% | Accuracy 79.67% |

For the submitted model, at threshold 0.9129, the false accept rate is 21.17% and the false reject rate is 19.50%.

### Identification (53 known, 24 unknown people, 713 queries)

Gallery: 3 images per known person.

| Matcher, threshold | Known correct | Unknown rejected |
|---|---|---|
| Nearest neighbour, 0.9129 | 22.0% | 0.0% |
| Class centroid, 0.9129 | 22.8% | 0.0% |
| Nearest neighbour, 0.4 | 21.4% | 10.8% |
| Class centroid, 0.4 | 21.4% | 32.0% |

Class centroid was chosen: it rejected more unknown faces at 0.4 and needs only one comparison per person. Identification needs a stricter threshold than verification because each face is compared with every person in the gallery.

### Semi-hard mining experiment

A second model was trained with P×K batches (16 people, 4 images each) and semi-hard mining, for 50 epochs. It performed worse, so it was not used.

| Metric | Random triplets (submitted) | Semi-hard |
|---|---|---|
| AUC | 0.8648 | 0.7793 |
| Accuracy | 79.67% | 74.58% |
| Known correct (centroid) | 22.8% | 12.4% |

The runs also differed in sampling, identities used and updates per epoch, so the gap cannot be put down to mining alone.

## Limitations

- Identification accuracy is low, and most unknown faces can still be accepted.
- Thresholds were chosen on the test identities, so the results are likely optimistic. There is no separate validation set.
- Training uses a centre crop, while the app uses a Haar face crop with CLAHE, so test results may not reflect live performance.
