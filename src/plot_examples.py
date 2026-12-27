import json
import os
import random
import torch
import matplotlib.pyplot as plt
from PIL import Image
from torchvision import transforms

from model import FaceEmbeddingNet

SPLIT_PATH = "splits/test_split.json"
WEIGHTS_PATH = "weights/model.pth"
CONFIG_PATH = "weights/config.json"
PLOT_PATH = "plots/correct_wrong_examples.png"


def main():
    random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(CONFIG_PATH, "r") as f:
        config = json.load(f)
    threshold = float(config.get("threshold", 0.9129))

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

    with open(SPLIT_PATH, "r") as f:
        test_data = json.load(f)

    valid_same = [k for k, v in test_data.items() if len(v) >= 2]
    all_ids = list(test_data.keys())

    @torch.no_grad()
    def get_emb(path):
        img = Image.open(path).convert("RGB")
        t = transform(img).unsqueeze(0).to(device)
        return model(t).squeeze(0).cpu(), img

    examples = {"TP (Same, Correct)": None, "TN (Diff, Correct)": None,
                "FP (Diff, Wrong)": None, "FN (Same, Wrong)": None}

    # Find one same-person correct (TP) and one wrong (FN)
    random.shuffle(valid_same)
    for person in valid_same:
        if examples["TP (Same, Correct)"] and examples["FN (Same, Wrong)"]:
            break
        p1, p2 = test_data[person][0], test_data[person][1]
        if not (os.path.exists(p1) and os.path.exists(p2)):
            continue
        e1, img1 = get_emb(p1)
        e2, img2 = get_emb(p2)
        dist = float(torch.norm(e1 - e2))
        if dist <= threshold and not examples["TP (Same, Correct)"]:
            examples["TP (Same, Correct)"] = (img1, img2, dist, person, person)
        elif dist > threshold and not examples["FN (Same, Wrong)"]:
            examples["FN (Same, Wrong)"] = (img1, img2, dist, person, person)

    # Find one diff-person correct (TN) and one wrong (FP)
    for _ in range(200):
        if examples["TN (Diff, Correct)"] and examples["FP (Diff, Wrong)"]:
            break
        id1, id2 = random.sample(all_ids, 2)
        p1, p2 = test_data[id1][0], test_data[id2][0]
        if not (os.path.exists(p1) and os.path.exists(p2)):
            continue
        e1, img1 = get_emb(p1)
        e2, img2 = get_emb(p2)
        dist = float(torch.norm(e1 - e2))
        if dist > threshold and not examples["TN (Diff, Correct)"]:
            examples["TN (Diff, Correct)"] = (img1, img2, dist, id1, id2)
        elif dist <= threshold and not examples["FP (Diff, Wrong)"]:
            examples["FP (Diff, Wrong)"] = (img1, img2, dist, id1, id2)

    os.makedirs("plots", exist_ok=True)
    fig, axes = plt.subplots(4, 2, figsize=(7, 11))
    for row, (title, item) in enumerate(examples.items()):
        if item is None:
            continue
        img1, img2, dist, n1, n2 = item
        axes[row, 0].imshow(img1)
        axes[row, 0].set_title(f"{n1}", fontsize=9)
        axes[row, 0].axis("off")

        axes[row, 1].imshow(img2)
        axes[row, 1].set_title(f"{n2} | dist={dist:.3f}", fontsize=9)
        axes[row, 1].axis("off")

        fig.text(0.5, 1.0 - (row + 0.08) / 4.0, f"{title} (thresh={threshold})",
                 ha="center", va="top", fontsize=10, fontweight="bold")

    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig(PLOT_PATH, dpi=150)
    plt.close()
    print(f"Saved examples plot to: {PLOT_PATH}")


if __name__ == "__main__":
    main()