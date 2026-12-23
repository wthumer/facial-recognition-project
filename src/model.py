import torch
import torch.nn as nn
import torch.nn.functional as F


class FaceEmbeddingNet(nn.Module):
    """
    Lightweight CNN that maps a 128x128 RGB face image to an L2-normalized
    128-dimensional embedding vector on the unit hypersphere.
    """

    def __init__(self, embedding_dim=128):
        super().__init__()
        self.features = nn.Sequential(
            # Block 1: (3, 128, 128) -> (32, 64, 64)
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            # Block 2: (32, 64, 64) -> (64, 32, 32)
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            # Block 3: (64, 32, 32) -> (128, 16, 16)
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            # Block 4: (128, 16, 16) -> (256, 8, 8)
            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(256, embedding_dim),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        x = self.fc(x)
        # L2-normalize so all embeddings lie on the unit hypersphere (norm = 1)
        x = F.normalize(x, p=2, dim=1)
        return x


class SiameseNetwork(nn.Module):
    """
    Siamese wrapper passing Anchor, Positive, and Negative through the
    EXACT SAME FaceEmbeddingNet instance (shared weights).
    """

    def __init__(self, embedding_dim=128):
        super().__init__()
        self.embedding_net = FaceEmbeddingNet(embedding_dim=embedding_dim)

    def forward_one(self, x):
        return self.embedding_net(x)

    def forward(self, anchor, positive, negative):
        emb_a = self.forward_one(anchor)
        emb_p = self.forward_one(positive)
        emb_n = self.forward_one(negative)
        return emb_a, emb_p, emb_n


if __name__ == "__main__":
    model = SiameseNetwork(embedding_dim=128)
    dummy = torch.randn(4, 3, 128, 128)
    emb_a, emb_p, emb_n = model(dummy, dummy, dummy)

    print("SiameseNetwork sanity check passed!")
    print(f"Embedding shape      : {emb_a.shape}")
    print(f"Embedding L2 norms   : {torch.norm(emb_a, p=2, dim=1)}")
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Trainable parameters : {total_params:,}")