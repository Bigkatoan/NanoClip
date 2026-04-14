"""Zero-shot retrieval metrics for NanoClip evaluation."""

import torch


def compute_retrieval_metrics(
    image_embeds: torch.Tensor,
    text_embeds: torch.Tensor,
    ks: tuple[int, ...] = (1, 5, 10),
) -> dict[str, float]:
    """Compute image→text and text→image retrieval Recall@K.

    Assumes that ``image_embeds[i]`` and ``text_embeds[i]`` are positive pairs
    (same index = match). Both tensors must be L2-normalized.

    Args:
        image_embeds: (N, D) normalized image embeddings.
        text_embeds:  (N, D) normalized text embeddings.
        ks: Recall@K values to compute (default (1, 5, 10)).

    Returns:
        Dict with keys like ``"i2t_r1"``, ``"i2t_r5"``, ``"t2i_r1"``, etc.
    """
    n = image_embeds.shape[0]
    sim = image_embeds @ text_embeds.T  # (N, N)
    results = {}

    for direction, scores in [("i2t", sim), ("t2i", sim.T)]:
        ranked = scores.argsort(dim=-1, descending=True)  # (N, N)
        for k in ks:
            # Check if the positive (diagonal) is in the top-k
            top_k = ranked[:, :k]
            ground_truth = torch.arange(n, device=image_embeds.device).unsqueeze(1)
            hits = (top_k == ground_truth).any(dim=1).float().mean().item()
            results[f"{direction}_r{k}"] = hits

    return results
