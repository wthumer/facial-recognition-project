import json
import random
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


def get_transforms(img_size=128, is_train=True):
    """
    Center-crops deepfunneled LFW images to remove black alignment borders,
    resizes to fixed dimensions, and applies light augmentation during training.
    """
    if is_train:
        return transforms.Compose([
            transforms.CenterCrop(170),  # Cuts out black rotation corners
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ])
    else:
        return transforms.Compose([
            transforms.CenterCrop(170),
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ])


class TripletLFWDataset(Dataset):
    """
    Custom PyTorch Dataset that generates (anchor, positive, negative) triplets
    on the fly from a person-disjoint JSON split.
    """

    def __init__(self, split_json_path, transform=None, samples_per_epoch=2000):
        with open(split_json_path, "r") as f:
            self.person_to_images = json.load(f)

        self.identities = list(self.person_to_images.keys())
        self.transform = transform
        self.samples_per_epoch = samples_per_epoch

    def __len__(self):
        return self.samples_per_epoch

    def _load_image(self, path):
        with Image.open(path) as img:
            img = img.convert("RGB")
            if self.transform:
                img = self.transform(img)
            return img

    def __getitem__(self, idx):
        # 1. Sample anchor identity uniformly (prevents George W. Bush bias)
        anchor_person = random.choice(self.identities)
        pos_paths = self.person_to_images[anchor_person]

        # 2. Sample two DISTINCT images of the same person
        anchor_path, positive_path = random.sample(pos_paths, 2)

        # 3. Sample a DIFFERENT identity for the negative
        neg_person = random.choice(self.identities)
        while neg_person == anchor_person:
            neg_person = random.choice(self.identities)
        negative_path = random.choice(self.person_to_images[neg_person])

        # 4. Load and transform
        anchor = self._load_image(anchor_path)
        positive = self._load_image(positive_path)
        negative = self._load_image(negative_path)

        return anchor, positive, negative


if __name__ == "__main__":
    # Quick sanity check
    transform = get_transforms(img_size=128, is_train=True)
    dataset = TripletLFWDataset(
        split_json_path="splits/train_split.json",
        transform=transform,
        samples_per_epoch=100,
    )
    loader = DataLoader(dataset, batch_size=16, shuffle=True)

    anchor_b, pos_b, neg_b = next(iter(loader))
    print("Triplet DataLoader sanity check passed!")
    print(f"Anchor batch shape   : {anchor_b.shape}")
    print(f"Positive batch shape : {pos_b.shape}")
    print(f"Negative batch shape : {neg_b.shape}")