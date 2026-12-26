import os
import json
import time
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
import matplotlib.pyplot as plt
from tqdm import tqdm

from dataset import TripletLFWDataset
from model import SiameseNetwork
from loss import TripletLoss

# --- Training Configuration ---
CONFIG = {
    "train_split": "splits/train_split.json",
    "img_size": 128,
    "embedding_dim": 128,
    "margin": 0.8,
    "batch_size": 32,
    "epochs": 50,
    "samples_per_epoch": 3200,
    "learning_rate": 3e-4,
    "weight_decay": 1e-4,
    "seed": 42,
    "weights_dir": "weights",
    "plots_dir": "plots",
}


def train():
    torch.manual_seed(CONFIG["seed"])
    os.makedirs(CONFIG["weights_dir"], exist_ok=True)
    os.makedirs(CONFIG["plots_dir"], exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on device: {device}")

    # 1. Dataset & DataLoader (with strong lighting & tilt augmentations)
    img_size = CONFIG["img_size"]
    train_transform = transforms.Compose([
        transforms.CenterCrop(170),
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ColorJitter(brightness=0.5, contrast=0.5, saturation=0.3, hue=0.05),
        transforms.RandomGrayscale(p=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])

    train_dataset = TripletLFWDataset(
        split_json_path=CONFIG["train_split"],
        transform=train_transform,
        samples_per_epoch=CONFIG["samples_per_epoch"],
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=CONFIG["batch_size"],
        shuffle=True,
        num_workers=0,
    )

    # 2. Model, Loss, Optimizer & Scheduler
    model = SiameseNetwork(embedding_dim=CONFIG["embedding_dim"]).to(device)
    criterion = TripletLoss(margin=CONFIG["margin"])
    optimizer = optim.AdamW(
        model.parameters(),
        lr=CONFIG["learning_rate"],
        weight_decay=CONFIG["weight_decay"],
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=CONFIG["epochs"], eta_min=1e-5
    )

    epoch_losses = []
    pos_dists_history = []
    neg_dists_history = []
    best_loss = float("inf")
    start_time = time.time()

    # 3. Training Loop
    for epoch in range(1, CONFIG["epochs"] + 1):
        model.train()
        running_loss = 0.0
        running_pos_dist = 0.0
        running_neg_dist = 0.0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch:02d}/{CONFIG['epochs']}")
        for anchor, positive, negative in pbar:
            anchor = anchor.to(device)
            positive = positive.to(device)
            negative = negative.to(device)

            optimizer.zero_grad()
            emb_a, emb_p, emb_n = model(anchor, positive, negative)
            loss = criterion(emb_a, emb_p, emb_n)
            loss.backward()
            optimizer.step()

            # Track batch distances for monitoring separation
            with torch.no_grad():
                d_ap = F.pairwise_distance(emb_a, emb_p).mean().item()
                d_an = F.pairwise_distance(emb_a, emb_n).mean().item()

            running_loss += loss.item()
            running_pos_dist += d_ap
            running_neg_dist += d_an
            pbar.set_postfix({
                "loss": f"{loss.item():.4f}",
                "d(A,P)": f"{d_ap:.3f}",
                "d(A,N)": f"{d_an:.3f}",
            })

        scheduler.step()

        num_batches = len(train_loader)
        avg_loss = running_loss / num_batches
        avg_d_ap = running_pos_dist / num_batches
        avg_d_an = running_neg_dist / num_batches

        epoch_losses.append(avg_loss)
        pos_dists_history.append(avg_d_ap)
        neg_dists_history.append(avg_d_an)

        print(
            f"Epoch {epoch:02d} Summary | Loss: {avg_loss:.4f} | "
            f"Avg d(A,P): {avg_d_ap:.4f} | Avg d(A,N): {avg_d_an:.4f} | "
            f"LR: {scheduler.get_last_lr()[0]:.6f}"
        )

        # Save best checkpoint
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(
                model.embedding_net.state_dict(),
                os.path.join(CONFIG["weights_dir"], "model.pth"),
            )

    elapsed = time.time() - start_time
    print("=" * 60)
    print(f"Training complete in {elapsed/60:.2f} min | Best Loss: {best_loss:.4f}")
    print(f"Saved weights to: {os.path.join(CONFIG['weights_dir'], 'model.pth')}")

    # 4. Save Config for Testing (Part C) & FastAPI (Part D)
    config_out = {
        "img_size": CONFIG["img_size"],
        "embedding_dim": CONFIG["embedding_dim"],
        "margin": CONFIG["margin"],
        "center_crop": 170,
        "normalize_mean": [0.5, 0.5, 0.5],
        "normalize_std": [0.5, 0.5, 0.5],
        "best_train_loss": round(best_loss, 4),
    }
    config_path = os.path.join(CONFIG["weights_dir"], "config.json")
    with open(config_path, "w") as f:
        json.dump(config_out, f, indent=2)
    print(f"Saved config to : {config_path}")

    # 5. Plot Loss & Distance Separation Curves
    epochs_range = range(1, CONFIG["epochs"] + 1)

    plt.figure(figsize=(12, 4.5))

    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, epoch_losses, marker="o", color="#2b6cb0", label="Triplet Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training Triplet Loss Curve")
    plt.grid(True, alpha=0.3)
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, pos_dists_history, marker="o", color="#38a169", label="Avg d(A, P) Same Person")
    plt.plot(epochs_range, neg_dists_history, marker="s", color="#e53e3e", label="Avg d(A, N) Diff Person")
    plt.xlabel("Epoch")
    plt.ylabel("Euclidean Distance")
    plt.title("Embedding Distance Separation")
    plt.grid(True, alpha=0.3)
    plt.legend()

    plt.tight_layout()
    plot_path = os.path.join(CONFIG["plots_dir"], "training_curves.png")
    plt.savefig(plot_path, dpi=150)
    plt.close()
    print(f"Saved curves to : {plot_path}")
    print("=" * 60)


if __name__ == "__main__":
    train()