import os
from collections import Counter
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

# --- Configuration ---
DATA_DIR = os.path.join("data", "lfw-deepfunneled", "lfw-deepfunneled")
PLOTS_DIR = "plots"
os.makedirs(PLOTS_DIR, exist_ok=True)


def explore_lfw(data_dir):
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(
            f"Dataset folder not found at '{data_dir}'. Check your nesting."
        )

    person_counts = {}
    image_sizes = []
    sample_images = []  # (name, image_path)

    # Scan all identity folders
    for person in sorted(os.listdir(data_dir)):
        person_path = os.path.join(data_dir, person)
        if not os.path.isdir(person_path):
            continue

        images = [
            f for f in os.listdir(person_path)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ]
        count = len(images)
        if count > 0:
            person_counts[person] = count

            # Collect image dimensions (check every image)
            for img_name in images:
                img_path = os.path.join(person_path, img_name)
                with Image.open(img_path) as img:
                    image_sizes.append(img.size)  # (width, height)

            # Save a few samples for visual inspection
            if len(sample_images) < 12 and count >= 2:
                sample_images.append((person, os.path.join(person_path, images[0])))

    # --- Summary Statistics ---
    counts = np.array(list(person_counts.values()))
    total_people = len(person_counts)
    total_images = int(counts.sum())

    single_img = int(np.sum(counts == 1))
    at_least_2 = int(np.sum(counts >= 2))
    at_least_5 = int(np.sum(counts >= 5))
    at_least_10 = int(np.sum(counts >= 10))
    at_least_20 = int(np.sum(counts >= 20))

    size_counts = Counter(image_sizes)

    print("=" * 50)
    print("LFW DATASET SUMMARY")
    print("=" * 50)
    print(f"Total unique people (identities) : {total_people}")
    print(f"Total images                     : {total_images}")
    print(f"Min / Median / Mean / Max per person: "
          f"{counts.min()} / {np.median(counts):.1f} / {counts.mean():.2f} / {counts.max()}")
    print("-" * 50)
    print("CLASS IMBALANCE BREAKDOWN (crucial for Triplet Loss):")
    print(f"  People with == 1 image  : {single_img} ({single_img/total_people*100:.1f}%) -> cannot form anchor-positive pairs")
    print(f"  People with >= 2 images : {at_least_2} ({at_least_2/total_people*100:.1f}%) -> usable for triplets")
    print(f"  People with >= 5 images : {at_least_5} ({at_least_5/total_people*100:.1f}%)")
    print(f"  People with >= 10 images: {at_least_10} ({at_least_10/total_people*100:.1f}%)")
    print(f"  People with >= 20 images: {at_least_20} ({at_least_20/total_people*100:.1f}%)")
    print("-" * 50)
    print("IMAGE SIZES (width, height):")
    for size, num in size_counts.most_common(5):
        print(f"  {size}: {num} images")
    print("=" * 50)

    # --- Plot 1: Top 20 Most Frequent People ---
    top_20 = sorted(person_counts.items(), key=lambda x: x[1], reverse=True)[:20]
    names = [item[0].replace("_", " ") for item in top_20]
    vals = [item[1] for item in top_20]

    plt.figure(figsize=(12, 6))
    plt.barh(names[::-1], vals[::-1], color="#2b6cb0")
    plt.xlabel("Number of Images")
    plt.title("Top 20 Identities in LFW by Image Count")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "top20_identities.png"), dpi=150)
    plt.close()

    # --- Plot 2: Images per Person Distribution (Log Scale) ---
    plt.figure(figsize=(10, 5))
    plt.hist(counts, bins=50, color="#dd6b20", edgecolor="black", alpha=0.85)
    plt.yscale("log")
    plt.xlabel("Images per Person")
    plt.ylabel("Number of People (Log Scale)")
    plt.title("LFW Class Imbalance: Distribution of Images per Person")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "class_imbalance_hist.png"), dpi=150)
    plt.close()

    # --- Plot 3: Triplet Eligibility Breakdown ---
    labels = ["1 Image\n(Unusable)", "2-4 Images", "5-9 Images", "10-19 Images", "20+ Images"]
    bucket_vals = [
        single_img,
        int(np.sum((counts >= 2) & (counts <= 4))),
        int(np.sum((counts >= 5) & (counts <= 9))),
        int(np.sum((counts >= 10) & (counts <= 19))),
        at_least_20,
    ]

    plt.figure(figsize=(9, 5))
    bars = plt.bar(labels, bucket_vals, color=["#e53e3e", "#38a169", "#319795", "#3182ce", "#805ad5"])
    plt.ylabel("Number of Identities")
    plt.title("Identities by Image Count Bucket (Triplet Loss Readiness)")
    for bar, v in zip(bars, bucket_vals):
        plt.text(bar.get_x() + bar.get_width() / 2, v + 40, str(v), ha="center", fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "triplet_readiness_buckets.png"), dpi=150)
    plt.close()

    # --- Plot 4: Sample Faces Grid ---
    fig, axes = plt.subplots(3, 4, figsize=(10, 8))
    for ax, (name, path) in zip(axes.flat, sample_images):
        with Image.open(path) as img:
            ax.imshow(img)
        ax.set_title(name.replace("_", " "), fontsize=9)
        ax.axis("off")
    plt.suptitle("Sample LFW Images", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "sample_faces.png"), dpi=150)
    plt.close()

    print(f"Saved 4 plots to '{PLOTS_DIR}/'.")


if __name__ == "__main__":
    explore_lfw(DATA_DIR)