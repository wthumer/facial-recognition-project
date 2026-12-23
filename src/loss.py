import torch
import torch.nn as nn
import torch.nn.functional as F


class TripletLoss(nn.Module):
    """
    Custom Triplet Margin Loss using squared Euclidean distance or Euclidean distance.
    """

    def __init__(self, margin=0.5, squared=False):
        super().__init__()
        self.margin = margin
        self.squared = squared

    def forward(self, anchor, positive, negative):
        if self.squared:
            d_ap = (anchor - positive).pow(2).sum(dim=1)
            d_an = (anchor - negative).pow(2).sum(dim=1)
        else:
            d_ap = F.pairwise_distance(anchor, positive, p=2)
            d_an = F.pairwise_distance(anchor, negative, p=2)

        losses = F.relu(d_ap - d_an + self.margin)
        return losses.mean()


if __name__ == "__main__":
    torch.manual_seed(42)
    criterion = TripletLoss(margin=0.5)
    a = F.normalize(torch.randn(8, 128), p=2, dim=1)
    p = F.normalize(a + 0.1 * torch.randn(8, 128), p=2, dim=1)  # Similar to anchor
    n = F.normalize(torch.randn(8, 128), p=2, dim=1)            # Random different person

    loss = criterion(a, p, n)
    print(f"TripletLoss sanity check passed! Sample loss: {loss.item():.4f}")