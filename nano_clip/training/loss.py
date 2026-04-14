"""InfoNCE contrastive loss for NanoClip."""

import torch
import torch.nn.functional as F


def info_nce_loss(
    image_embeds: torch.Tensor,
    text_embeds: torch.Tensor,
    temperature: torch.Tensor,
) -> torch.Tensor:
    """Symmetric InfoNCE (CLIP-style) contrastive loss.

    Both ``image_embeds`` and ``text_embeds`` must already be L2-normalized.
    The diagonal of the similarity matrix is treated as the positive pair.

    Args:
        image_embeds: (B, D) normalized image embeddings.
        text_embeds:  (B, D) normalized text embeddings.
        temperature:  Scalar tensor (clamped externally to a safe range).

    Returns:
        Scalar mean loss (average of image→text and text→image directions).
    """
    logits = (image_embeds @ text_embeds.T) * temperature  # (B, B)
    labels = torch.arange(logits.shape[0], device=logits.device)
    loss_i2t = F.cross_entropy(logits, labels)
    loss_t2i = F.cross_entropy(logits.T, labels)
    return (loss_i2t + loss_t2i) / 2.0
