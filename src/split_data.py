import os
import json
import random

# --- Configuration ---
DATA_DIR = os.path.join("data", "lfw-deepfunneled", "lfw-deepfunneled")
SPLITS_DIR = "splits"
MIN_IMAGES_PER_PERSON = 2  # Required to form anchor-positive pairs
TRAIN_RATIO = 0.8          # 80% identities for train, 20% for unseen test
RANDOM_SEED = 42           # Fixed seed for reproducible splits

os.makedirs(SPLITS_DIR, exist_ok=True)


def create_unseen_split(data_dir, min_images=2, train_ratio=0.8, seed=42):
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(
            f"Dataset folder not found at '{data_dir}'. Check your path."
        )

    usable_identities = {}

    # 1. Collect all identities with >= min_images
    for person in sorted(os.listdir(data_dir)):
        person_path = os.path.join(data_dir, person)
        if not os.path.isdir(person_path):
            continue

        images = sorted([
            os.path.join(person_path, f)
            for f in os.listdir(person_path)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ])

        if len(images) >= min_images:
            usable_identities[person] = images

    all_people = list(usable_identities.keys())
    print(f"Total usable identities (>= {min_images} images): {len(all_people)}")

    # 2. Shuffle identities deterministically and split by PERSON
    rng = random.Random(seed)
    rng.shuffle(all_people)

    split_idx = int(len(all_people) * train_ratio)
    train_people = sorted(all_people[:split_idx])
    test_people = sorted(all_people[split_idx:])

    # 3. Build dictionaries mapping identity -> list of image paths
    train_split = {p: usable_identities[p] for p in train_people}
    test_split = {p: usable_identities[p] for p in test_people}

    # 4. Sanity check: guarantee zero identity leakage
    overlap = set(train_split.keys()) & set(test_split.keys())
    assert len(overlap) == 0, f"DATA LEAKAGE DETECTED! Overlap: {overlap}"

    # 5. Count total images in each split
    train_imgs = sum(len(v) for v in train_split.values())
    test_imgs = sum(len(v) for v in test_split.values())

    # 6. Save splits to JSON
    train_path = os.path.join(SPLITS_DIR, "train_split.json")
    test_path = os.path.join(SPLITS_DIR, "test_split.json")

    with open(train_path, "w") as f:
        json.dump(train_split, f, indent=2)
    with open(test_path, "w") as f:
        json.dump(test_split, f, indent=2)

    print("=" * 50)
    print("UNSEEN-IDENTITY TRAIN/TEST SPLIT COMPLETE")
    print("=" * 50)
    print(f"Train identities : {len(train_split)} ({train_imgs} images)")
    print(f"Test identities  : {len(test_split)} ({test_imgs} images)")
    print(f"Identity overlap : {len(overlap)} (verified zero leakage)")
    print(f"Saved to         : {train_path}, {test_path}")
    print("=" * 50)


if __name__ == "__main__":
    create_unseen_split(
        data_dir=DATA_DIR,
        min_images=MIN_IMAGES_PER_PERSON,
        train_ratio=TRAIN_RATIO,
        seed=RANDOM_SEED,
    )