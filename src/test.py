import os
import json
import random
import numpy as np
import torch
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


def run_identification(test_split, emb_cache, threshold, seed=42):
    """
    Identification evaluation using precomputed embeddings in emb_cache.
    test_split: dict mapping person_name -> list of image paths
    emb_cache:  dict mapping image_path -> 1D numpy array or torch tensor (normalized embedding)
    threshold:  distance threshold from verification ROC
    """
    rng = random.Random(seed)

    # 1. Pick people with at least 5 images that exist in emb_cache
    eligible = []
    for person, paths in test_split.items():
        valid_paths = [p for p in paths if p in emb_cache]
        if len(valid_paths) >= 5:
            eligible.append((person, valid_paths))

    if len(eligible) < 2:
        print("Not enough identities with >= 5 cached images for identification.")
        return

    rng.shuffle(eligible)
    split_idx = int(0.7 * len(eligible))
    known_people = eligible[:split_idx]
    unknown_people = eligible[split_idx:]

    def to_np(vec):
        if hasattr(vec, "detach"):
            return vec.detach().cpu().numpy().astype(np.float32)
        return np.asarray(vec, dtype=np.float32)

    # 2. Build gallery (3 images per known person) and queries
    gallery_nn = []        # list of (person, embedding)
    gallery_centroid = {}  # person -> normalized mean embedding
    queries = []           # list of (true_label, embedding), true_label = "Unknown" for unknowns

    for person, paths in known_people:
        paths_copy = paths[:]
        rng.shuffle(paths_copy)
        gallery_paths = paths_copy[:3]
        query_paths = paths_copy[3:]

        g_embs = [to_np(emb_cache[p]) for p in gallery_paths]
        for e in g_embs:
            gallery_nn.append((person, e))

        mean_emb = np.mean(g_embs, axis=0)
        norm = np.linalg.norm(mean_emb)
        if norm > 0:
            mean_emb = mean_emb / norm
        gallery_centroid[person] = mean_emb

        for p in query_paths:
            queries.append((person, to_np(emb_cache[p])))

    for person, paths in unknown_people:
        for p in paths:
            queries.append(("Unknown", to_np(emb_cache[p])))

    # 3 & 4. Two matchers with threshold rejection
    def match_nearest_neighbour(q_emb):
        best_name = "Unknown"
        best_dist = float("inf")
        for g_name, g_emb in gallery_nn:
            dist = float(np.linalg.norm(q_emb - g_emb))
            if dist < best_dist:
                best_dist = dist
                best_name = g_name
        return best_name if best_dist <= threshold else "Unknown"

    def match_class_centroid(q_emb):
        best_name = "Unknown"
        best_dist = float("inf")
        for g_name, c_emb in gallery_centroid.items():
            dist = float(np.linalg.norm(q_emb - c_emb))
            if dist < best_dist:
                best_dist = dist
                best_name = g_name
        return best_name if best_dist <= threshold else "Unknown"

    # 5. Evaluate and print results
    print("\n" + "=" * 60)
    print(f"IDENTIFICATION EVALUATION (threshold = {threshold:.4f})")
    print(f"Known IDs: {len(known_people)} | Unknown IDs: {len(unknown_people)} | Total Queries: {len(queries)}")
    print("=" * 60)

    for label, matcher in [
        ("Nearest Neighbour", match_nearest_neighbour),
        ("Class Centroid", match_class_centroid),
    ]:
        known_total = 0
        known_correct = 0
        unknown_total = 0
        unknown_rejected = 0

        for true_name, q_emb in queries:
            pred_name = matcher(q_emb)
            if true_name == "Unknown":
                unknown_total += 1
                if pred_name == "Unknown":
                    unknown_rejected += 1
            else:
                known_total += 1
                if pred_name == true_name:
                    known_correct += 1

        known_acc = 100.0 * known_correct / max(known_total, 1)
        unknown_rej = 100.0 * unknown_rejected / max(unknown_total, 1)
        print(
            f"{label:18s} | Known Correct: {known_correct}/{known_total} ({known_acc:5.1f}%) "
            f"| Unknown Rejected: {unknown_rejected}/{unknown_total} ({unknown_rej:5.1f}%)"
        )
    print("=" * 60)


def sweep_identification_thresholds(
    test_split,
    emb_cache,
    thresholds=(0.4, 0.5, 0.6, 0.65, 0.7, 0.8, 0.9129),
    seed=42,
):
    """
    Evaluates Nearest Neighbour and Class Centroid identification across multiple
    distance thresholds using the exact same gallery/query split.
    """
    rng = random.Random(seed)

    eligible = []
    for person, paths in test_split.items():
        valid_paths = [p for p in paths if p in emb_cache]
        if len(valid_paths) >= 5:
            eligible.append((person, valid_paths))

    if len(eligible) < 2:
        print("Not enough identities with >= 5 cached images for threshold sweep.")
        return

    rng.shuffle(eligible)
    split_idx = int(0.7 * len(eligible))
    known_people = eligible[:split_idx]
    unknown_people = eligible[split_idx:]

    def to_np(vec):
        if hasattr(vec, "detach"):
            return vec.detach().cpu().numpy().astype(np.float32)
        return np.asarray(vec, dtype=np.float32)

    gallery_nn = []
    gallery_centroid = {}
    queries = []

    for person, paths in known_people:
        paths_copy = paths[:]
        rng.shuffle(paths_copy)
        gallery_paths = paths_copy[:3]
        query_paths = paths_copy[3:]

        g_embs = [to_np(emb_cache[p]) for p in gallery_paths]
        for e in g_embs:
            gallery_nn.append((person, e))

        mean_emb = np.mean(g_embs, axis=0)
        norm = np.linalg.norm(mean_emb)
        if norm > 0:
            mean_emb = mean_emb / norm
        gallery_centroid[person] = mean_emb

        for p in query_paths:
            queries.append((person, to_np(emb_cache[p])))

    for person, paths in unknown_people:
        for p in paths:
            queries.append(("Unknown", to_np(emb_cache[p])))

    nn_matches = []
    cc_matches = []
    for true_name, q_emb in queries:
        best_nn_name, best_nn_dist = "Unknown", float("inf")
        for g_name, g_emb in gallery_nn:
            d = float(np.linalg.norm(q_emb - g_emb))
            if d < best_nn_dist:
                best_nn_dist, best_nn_name = d, g_name
        nn_matches.append((true_name, best_nn_name, best_nn_dist))

        best_cc_name, best_cc_dist = "Unknown", float("inf")
        for g_name, c_emb in gallery_centroid.items():
            d = float(np.linalg.norm(q_emb - c_emb))
            if d < best_cc_dist:
                best_cc_dist, best_cc_name = d, g_name
        cc_matches.append((true_name, best_cc_name, best_cc_dist))

    print("\n" + "=" * 78)
    print(f"IDENTIFICATION THRESHOLD SWEEP (Known IDs: {len(known_people)} | Unknown IDs: {len(unknown_people)} | Queries: {len(queries)})")
    print("=" * 78)
    print(f"{'Thresh':>7} | {'NN Known %':>11} | {'NN Unk Rej %':>12} | {'CC Known %':>11} | {'CC Unk Rej %':>12}")
    print("-" * 78)

    for t in thresholds:
        def score(matches):
            k_tot = k_ok = u_tot = u_rej = 0
            for true_name, best_name, best_dist in matches:
                pred = best_name if best_dist <= t else "Unknown"
                if true_name == "Unknown":
                    u_tot += 1
                    if pred == "Unknown":
                        u_rej += 1
                else:
                    k_tot += 1
                    if pred == true_name:
                        k_ok += 1
            return (100.0 * k_ok / max(k_tot, 1)), (100.0 * u_rej / max(u_tot, 1))

        nn_k, nn_u = score(nn_matches)
        cc_k, cc_u = score(cc_matches)
        print(f"{t:>7.4f} | {nn_k:>10.1f}% | {nn_u:>11.1f}% | {cc_k:>10.1f}% | {cc_u:>11.1f}%")

    print("=" * 78)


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

    # --- 3. Identification Evaluation (Single Threshold & Multi-Threshold Sweep) ---
    run_identification(test_split, emb_cache, threshold=optimal_threshold)
    sweep_identification_thresholds(
        test_split,
        emb_cache,
        thresholds=[0.4, 0.5, 0.6, 0.65, 0.7, 0.8, 0.9129],
    )


if __name__ == "__main__":
    evaluate()