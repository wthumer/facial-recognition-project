import os
import json
import random
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from sklearn.metrics import roc_curve, auc
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
from tqdm import tqdm

from model import FaceEmbeddingNet

# --- Paths ---
WEIGHTS_PATH = os.path.join("weights", "model.pth")
CONFIG_PATH = os.path.join("weights", "config.json")
TEST_SPLIT_PATH = os.path.join("splits", "test_split.json")
PLOTS_DIR = "plots"

os.makedirs(PLOTS_DIR, exist_ok=True)


def load_model_and_config(device):
    with open(CONFIG_PATH, "r") as f:
        config = json.load(f)

    model = FaceEmbeddingNet(embedding_dim=config["embedding_dim"]).to(device)
    model.load_state_dict(torch.load(WEIGHTS_PATH, map_location=device, weights_only=True))
    model.eval()
    return model, config


def get_eval_transform(config):
    return transforms.Compose([
        transforms.CenterCrop(config.get("center_crop", 170)),
        transforms.Resize((config["img_size"], config["img_size"])),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=config.get("normalize_mean", [0.5, 0.5, 0.5]),
            std=config.get("normalize_std", [0.5, 0.5, 0.5]),
        ),
    ])


@torch.no_grad()
def compute_embedding(model, img_path, transform, device):
    with Image.open(img_path) as img:
        img = img.convert("RGB")
        tensor = transform(img).unsqueeze(0).to(device)
    emb = model(tensor)
    return emb.squeeze(0).cpu().numpy()


def generate_verification_pairs(test_split, num_pairs=1000, seed=42):
    """Generates balanced positive (label=1) and negative (label=0) pairs from unseen identities."""
    rng = random.Random(seed)
    identities = list(test_split.keys())
    pos_pairs = []
    neg_pairs = []

    # Positive pairs (same person, 2 distinct images)
    for _ in range(num_pairs // 2):
        person = rng.choice(identities)
        img1, img2 = rng.sample(test_split[person], 2)
        pos_pairs.append((img1, img2, 1))

    # Negative pairs (2 different people)
    for _ in range(num_pairs // 2):
        p1, p2 = rng.sample(identities, 2)
        img1 = rng.choice(test_split[p1])
        img2 = rng.choice(test_split[p2])
        neg_pairs.append((img1, img2, 0))

    pairs = pos_pairs + neg_pairs
    rng.shuffle(pairs)
    return pairs


def evaluate():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Evaluating on device: {device}")

    model, config = load_model_and_config(device)
    transform = get_eval_transform(config)

    with open(TEST_SPLIT_PATH, "r") as f:
        test_split = json.load(f)

    print(f"Loaded {len(test_split)} unseen test identities.")

    # --- 1. Cache Embeddings for Test Images ---
    emb_cache = {}
    all_test_imgs = [path for paths in test_split.values() for path in paths]
    for path in tqdm(all_test_imgs, desc="Extracting test embeddings"):
        emb_cache[path] = compute_embedding(model, path, transform, device)

    # --- 2. Verification Evaluation (ROC, AUC, Optimal Threshold) ---
    pairs = generate_verification_pairs(test_split, num_pairs=1200, seed=42)
    distances = []
    labels = []

    for img1, img2, label in pairs:
        d = np.linalg.norm(emb_cache[img1] - emb_cache[img2])
        distances.append(d)
        labels.append(label)

    distances = np.array(distances)
    labels = np.array(labels)

    # ROC expects higher score = positive class, so pass negative distance
    fpr, tpr, thresholds = roc_curve(labels, -distances)
    roc_auc = auc(fpr, tpr)

    # Optimal threshold via Youden's J statistic (maximize TPR - FPR)
    j_scores = tpr - fpr
    best_idx = np.argmax(j_scores)
    optimal_threshold = float(-thresholds[best_idx])

    # Metrics at optimal threshold
    preds = (distances <= optimal_threshold).astype(int)
    accuracy = float(np.mean(preds == labels))
    far = float(np.mean(preds[labels == 0] == 1))  # Impostor accepted
    frr = float(np.mean(preds[labels == 1] == 0))  # Genuine rejected

    print("=" * 60)
    print("UNSEEN-IDENTITY VERIFICATION RESULTS (Part C)")
    print("=" * 60)
    print(f"Pairs evaluated   : {len(pairs)} (600 same / 600 different)")
    print(f"ROC AUC           : {roc_auc:.4f}")
    print(f"Optimal Threshold : {optimal_threshold:.4f}")
    print(f"Accuracy          : {accuracy * 100:.2f}%")
    print(f"FAR (False Accept): {far * 100:.2f}%")
    print(f"FRR (False Reject): {frr * 100:.2f}%")
    print("=" * 60)

    # Save optimal threshold back into config.json for FastAPI (Part D)
    config["threshold"] = round(optimal_threshold, 4)
    config["test_auc"] = round(float(roc_auc), 4)
    config["test_accuracy"] = round(accuracy, 4)
    with open(CONFIG_PATH, "w") as f:
        json.dump(config, f, indent=2)
    print(f"Updated {CONFIG_PATH} with optimal threshold: {config['threshold']}")

    # --- Plot 1: ROC Curve ---
    plt.figure(figsize=(7, 6))
    plt.plot(fpr, tpr, color="#2b6cb0", lw=2, label=f"ROC Curve (AUC = {roc_auc:.3f})")
    plt.plot([0, 1], [0, 1], color="gray", linestyle="--", label="Random Guess")
    plt.scatter(fpr[best_idx], tpr[best_idx], color="#e53e3e", s=80, zorder=5,
                label=f"Optimal Thresh = {optimal_threshold:.3f}")
    plt.xlabel("False Positive Rate (FAR)")
    plt.ylabel("True Positive Rate (1 - FRR)")
    plt.title("ROC Curve — Unseen Test Identities")
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "roc_curve.png"), dpi=150)
    plt.close()

    # --- Plot 2: Distance Distribution Histogram ---
    pos_dists = distances[labels == 1]
    neg_dists = distances[labels == 0]

    plt.figure(figsize=(9, 5))
    plt.hist(pos_dists, bins=40, alpha=0.65, color="#38a169", label="Same Person (Positive)", density=True)
    plt.hist(neg_dists, bins=40, alpha=0.65, color="#e53e3e", label="Different Person (Negative)", density=True)
    plt.axvline(optimal_threshold, color="black", linestyle="--", lw=2,
                label=f"Threshold = {optimal_threshold:.3f}")
    plt.xlabel("Euclidean Distance")
    plt.ylabel("Density")
    plt.title("Distance Distribution: Same vs. Different Identities")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "distance_distributions.png"), dpi=150)
    plt.close()

    # --- Plot 3: t-SNE of Top 10 Unseen Identities ---
    top_test = sorted(test_split.items(), key=lambda x: len(x[1]), reverse=True)[:10]
    tsne_embs = []
    tsne_labels = []
    for name, paths in top_test:
        for p in paths[:15]:  # Cap at 15 images per person for readability
            tsne_embs.append(emb_cache[p])
            tsne_labels.append(name.replace("_", " "))

    tsne_embs = np.array(tsne_embs)
    if len(tsne_embs) > 10:
        perplexity = min(30, len(tsne_embs) - 1)
        coords = TSNE(n_components=2, perplexity=perplexity, random_state=42).fit_transform(tsne_embs)

        plt.figure(figsize=(10, 7))
        unique_names = sorted(set(tsne_labels))
        for name in unique_names:
            idx = [i for i, lbl in enumerate(tsne_labels) if lbl == name]
            plt.scatter(coords[idx, 0], coords[idx, 1], label=name, alpha=0.8, s=45)
        plt.title("t-SNE Visualization of Top 10 Unseen Test Identities")
        plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
        plt.tight_layout()
        plt.savefig(os.path.join(PLOTS_DIR, "tsne_embeddings.png"), dpi=150)
        plt.close()

    print(f"Saved evaluation plots to '{PLOTS_DIR}/' (roc_curve.png, distance_distributions.png, tsne_embeddings.png).")


if __name__ == "__main__":
    evaluate()