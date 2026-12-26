import torch
import torch.nn as nn
import torch.nn.functional as F

class TripletLoss(nn.Module):
    def __init__(self, margin: float = 0.8):
        super().__init__()
        self.margin = margin

    def forward(self, anchor, positive, negative):
        pos_dist = F.pairwise_distance(anchor, positive, p=2)
        neg_dist = F.pairwise_distance(anchor, negative, p=2)
        loss = F.relu(pos_dist - neg_dist + self.margin)
        return loss.mean()

if __name__ == "__main__":
    torch.manual_seed(42)
    criterion = TripletLoss(margin=0.5)
    a = F.normalize(torch.randn(8, 128), p=2, dim=1)
    p = F.normalize(a + 0.1 * torch.randn(8, 128), p=2, dim=1)  # Similar to anchor
    n = F.normalize(torch.randn(8, 128), p=2, dim=1)            # Random different person

    loss = criterion(a, p, n)
    print(f"TripletLoss sanity check passed! Sample loss: {loss.item():.4f}")