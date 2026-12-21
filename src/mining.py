import torch
import torch.nn.functional as F


def pairwise_distances(embeddings):
    """
    Computes the Euclidean (L2) pairwise distance matrix between all embeddings in a batch.
    Shape: (B, D) -> (B, B)
    """
    return torch.cdist(embeddings, embeddings, p=2.0)


def mine_triplets(embeddings, labels, margin=0.5, strategy="semi-hard"):
    """
    Selects (anchor, positive, negative) triplets from a batch of embeddings.

    Args:
        embeddings (Tensor): Shape (B, D), ideally L2-normalized.
        labels (Tensor): Shape (B,) integer identity labels.
        margin (float): Triplet loss margin (alpha).
        strategy (str): One of ["easy", "semi-hard", "hard", "all"].

    Returns:
        anchors, positives, negatives (Tensors): Each of shape (N, D)
        stats (dict): Summary statistics for logging/comparison.
    """
    dist_mat = pairwise_distances(embeddings)
    B = embeddings.size(0)

    # Boolean masks for valid (anchor, positive) and (anchor, negative) pairs
    labels_equal = labels.unsqueeze(0) == labels.unsqueeze(1)  # (B, B)
    eye = torch.eye(B, dtype=torch.bool, device=embeddings.device)
    pos_mask = labels_equal & ~eye   # Same person, different image
    neg_mask = ~labels_equal         # Different person

    # Compute (B, B, B) triplet distances: d(a, p) and d(a, n)
    d_ap = dist_mat.unsqueeze(2)     # (B, B, 1)
    d_an = dist_mat.unsqueeze(1)     # (B, 1, B)

    # Valid triplet mask: (a, p) is positive AND (a, n) is negative
    valid_triplets = pos_mask.unsqueeze(2) & neg_mask.unsqueeze(1)

    # Define strategy masks
    if strategy == "easy":
        # d(a, p) + margin < d(a, n)  --> loss = 0
        mask = valid_triplets & (d_ap + margin < d_an)
    elif strategy == "semi-hard":
        # d(a, p) < d(a, n) < d(a, p) + margin  --> stable, non-zero loss
        mask = valid_triplets & (d_ap < d_an) & (d_an < d_ap + margin)
    elif strategy == "hard":
        # d(a, n) < d(a, p)  --> negative is closer than positive (largest loss)
        mask = valid_triplets & (d_an < d_ap)
    elif strategy == "all":
        mask = valid_triplets
    else:
        raise ValueError(f"Unknown strategy: {strategy}. Choose from easy, semi-hard, hard, all.")

    indices = torch.nonzero(mask, as_tuple=False)  # (N, 3) -> [a_idx, p_idx, n_idx]
    total_valid = int(valid_triplets.sum().item())
    selected = indices.size(0)

    if selected == 0:
        empty = embeddings.new_empty((0, embeddings.size(1)))
        stats = {
            "strategy": strategy,
            "total_valid": total_valid,
            "selected": 0,
            "pct_selected": 0.0,
            "avg_d_ap": 0.0,
            "avg_d_an": 0.0,
            "avg_loss": 0.0,
        }
        return empty, empty, empty, stats

    a_idx, p_idx, n_idx = indices[:, 0], indices[:, 1], indices[:, 2]
    anchors = embeddings[a_idx]
    positives = embeddings[p_idx]
    negatives = embeddings[n_idx]

    # Compute metrics on the mined triplets
    ap_dists = dist_mat[a_idx, p_idx]
    an_dists = dist_mat[a_idx, n_idx]
    losses = F.relu(ap_dists - an_dists + margin)

    stats = {
        "strategy": strategy,
        "total_valid": total_valid,
        "selected": selected,
        "pct_selected": (selected / total_valid * 100.0) if total_valid > 0 else 0.0,
        "avg_d_ap": float(ap_dists.mean().item()),
        "avg_d_an": float(an_dists.mean().item()),
        "avg_loss": float(losses.mean().item()),
    }
    return anchors, positives, negatives, stats


def compare_mining_strategies(embeddings, labels, margin=0.5):
    """Prints a side-by-side comparison table of Easy, Semi-Hard, and Hard mining."""
    print("=" * 80)
    print(f"TRIPLET MINING COMPARISON (margin={margin}, batch_size={embeddings.size(0)})")
    print("=" * 80)
    print(f"{'Strategy':<12} {'Selected':<10} {'% of Valid':<12} {'Avg d(A,P)':<12} {'Avg d(A,N)':<12} {'Avg Loss':<10}")
    print("-" * 80)

    for strategy in ["easy", "semi-hard", "hard"]:
        _, _, _, s = mine_triplets(embeddings, labels, margin=margin, strategy=strategy)
        print(
            f"{s['strategy']:<12} {s['selected']:<10} {s['pct_selected']:>6.1f}%     "
            f"{s['avg_d_ap']:<12.4f} {s['avg_d_an']:<12.4f} {s['avg_loss']:<10.4f}"
        )
    print("=" * 80)


if __name__ == "__main__":
    # Sanity check with synthetic L2-normalized embeddings (4 identities, 4 images each)
    torch.manual_seed(42)
    num_identities = 4
    imgs_per_id = 4
    emb_dim = 128

    raw_emb = torch.randn(num_identities * imgs_per_id, emb_dim)
    norm_emb = F.normalize(raw_emb, p=2, dim=1)
    labels = torch.arange(num_identities).repeat_interleave(imgs_per_id)

    compare_mining_strategies(norm_emb, labels, margin=0.5)