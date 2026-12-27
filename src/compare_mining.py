import json
import os
import random
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from PIL import Image
from torchvision import transforms

from model import FaceEmbeddingNet

# --- Config ---
SPLIT_PATH = "splits/train_split.json"
WEIGHTS_PATH = "weights/model.pth"
CONFIG_PATH = "weights/config.json"
PLOT_PATH = "plots/mining_comparison.png"
NUM_IDENTITIES = 40
MAX_IMGS_PER_ID = 5


def main():
    torch.manual_seed(42)
    random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(CONFIG_PATH, "r") as f:
        config = json.load(f)
    margin = float(config.get("margin", 0.8))

    # Load model
    model = FaceEmbeddingNet(embedding_dim=config["embedding_dim"]).to(device)
    model.load_state_dict(torch.load(WEIGHTS_PATH, map_location=device, weights_only=True))
    model.eval()

    transform = transforms.Compose([
        transforms.CenterCrop(config.get("center_crop", 170)),
        transforms.Resize((config["img_size"], config["img_size"])),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=config.get("normalize_mean", [0.5, 0.5, 0.5]),
            std=config.get("normalize_std", [0.5, 0.5, 0.5]),
        ),
    ])

    # Load subset of train split with >= 2 images per person
    with open(SPLIT_PATH, "r") as f:
        split_data = json.load(f)

    valid_ids = [k for k, v in split_data.items() if len(v) >= 2]
    chosen_ids = random.sample(valid_ids, min(NUM_IDENTITIES, len(valid_ids)))

    embeddings = []
    labels = []

    print(f"Extracting embeddings for {len(chosen_ids)} identities on {device}...")
    with torch.no_grad():
        for label_idx, person in enumerate(chosen_ids):
            paths = split_data[person][:MAX_IMGS_PER_ID]
            for p in paths:
                if not os.path.exists(p):
                    continue
                img = Image.open(p).convert("RGB")
                t = transform(img).unsqueeze(0).to(device)
                emb = model(t).squeeze(0).cpu()
                embeddings.append(emb)
                labels.append(label_idx)

    embeddings = torch.stack(embeddings)
    labels = torch.tensor(labels)
    dist_mat = torch.cdist(embeddings, embeddings, p=2)

    easy_losses, semi_losses, hard_losses = [], [], []
    counts = {"Easy": 0, "Semi-Hard": 0, "Hard": 0}

    # Evaluate all valid (anchor, positive, negative) combinations on the subset
    N = len(labels)
    for a in range(N):
        pos_idxs = torch.where((labels == labels[a]) & (torch.arange(N) != a))[0]
        neg_idxs = torch.where(labels != labels[a])[0]
        if len(pos_idxs) == 0 or len(neg_idxs) == 0:
            continue

        # Take one positive and up to 15 random negatives per anchor
        p = pos_idxs[0].item()
        d_ap = dist_mat[a, p].item()

        sampled_negs = neg_idxs[torch.randperm(len(neg_idxs))[:15]]
        for n in sampled_negs:
            d_an = dist_mat[a, n.item()].item()
            loss = max(0.0, d_ap - d_an + margin)

            if d_an < d_ap:
                counts["Hard"] += 1
                hard_losses.append(loss)
            elif d_ap <= d_an < d_ap + margin:
                counts["Semi-Hard"] += 1
                semi_losses.append(loss)
            else:
                counts["Easy"] += 1
                easy_losses.append(loss)

    total = sum(counts.values())
    print("\n" + "=" * 55)
    print(f"TRIPLET MINING COMPARISON (margin = {margin})")
    print("=" * 55)
    for k, loss_list in [("Easy", easy_losses), ("Semi-Hard", semi_losses), ("Hard", hard_losses)]:
        pct = 100.0 * counts[k] / max(total, 1)
        avg_l = sum(loss_list) / max(len(loss_list), 1)
        print(f"{k:10s} | Count: {counts[k]:4d} ({pct:5.1f}%) | Avg Loss: {avg_l:.4f}")
    print("=" * 55)

    # Save comparison plot
    os.makedirs("plots", exist_ok=True)
    categories = ["Easy", "Semi-Hard", "Hard"]
    pcts = [100.0 * counts[c] / max(total, 1) for c in categories]
    avg_losses = [
        sum(easy_losses) / max(len(easy_losses), 1),
        sum(semi_losses) / max(len(semi_losses), 1),
        sum(hard_losses) / max(len(hard_losses), 1),
    ]
    colors = ["#22c55e", "#f59e0b", "#ef4444"]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    axes[0].bar(categories, pcts, color=colors)
    axes[0].set_title(f"Triplet Distribution (margin={margin})")
    axes[0].set_ylabel("Percentage of Triplets (%)")
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].bar(categories, avg_losses, color=colors)
    axes[1].set_title("Average Triplet Loss by Mining Strategy")
    axes[1].set_ylabel("Average Loss")
    axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(PLOT_PATH, dpi=150)
    plt.close()
    print(f"Saved comparison plot to: {PLOT_PATH}")


if __name__ == "__main__":
    main()