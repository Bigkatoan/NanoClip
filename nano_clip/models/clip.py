"""NanoClip: CLIP-style dual encoder combining NanoViT + NanoTextEncoder."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from nano_clip.models.image_encoder import NanoViT
from nano_clip.models.text_encoder import NanoTextEncoder


class NanoClip(nn.Module):
    """NanoClip combines image and text encoders for contrastive pre-training.

    Both encoders output L2-normalized embeddings in a shared ``proj_dim``
    dimensional space. A single learnable log-temperature scalar scales the
    logits before the contrastive loss is computed.

    Args:
        image_encoder: A NanoViT instance.
        text_encoder: A NanoTextEncoder instance.
        init_temp: Initial value of the temperature (log scale, default log(1/0.07)).
    """

    def __init__(
        self,
        image_encoder: NanoViT,
        text_encoder: NanoTextEncoder,
        init_temp: float = 2.659,  # log(1/0.07) ≈ 2.659 — CLIP standard init; must be < clamp max 4.6
    ) -> None:
        super().__init__()
        self.image_encoder = image_encoder
        self.text_encoder = text_encoder
        self.log_temperature = nn.Parameter(torch.tensor(init_temp))

    @property
    def temperature(self) -> torch.Tensor:
        return self.log_temperature.clamp(-4.6, 4.6).exp()

    def encode_image(self, images: torch.Tensor) -> torch.Tensor:
        """Return L2-normalized image embeddings, shape (B, proj_dim)."""
        return F.normalize(self.image_encoder(images), dim=-1)

    def encode_text(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Return L2-normalized text embeddings, shape (B, proj_dim)."""
        return F.normalize(self.text_encoder(input_ids), dim=-1)

    def forward(
        self, images: torch.Tensor, input_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            images:    (B, 3, H, W) float tensors.
            input_ids: (B, L) integer token ids.
        Returns:
            image_embeds: (B, proj_dim) normalized image embeddings.
            text_embeds:  (B, proj_dim) normalized text embeddings.
            temperature:  scalar tensor (clamped to [0.01, 100]).
        """
        image_embeds = self.encode_image(images)
        text_embeds = self.encode_text(input_ids)
        temp = self.log_temperature.clamp(-4.6, 4.6).exp()  # clamp to [0.01, 100]
        return image_embeds, text_embeds, temp

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


def build_nano_clip(
    img_size: int = 224,
    patch_size: int = 16,
    image_embed_dim: int = 384,
    image_depth: int = 8,
    image_heads: int = 6,
    vocab_size: int = 32000,
    max_len: int = 77,
    text_embed_dim: int = 256,
    text_depth: int = 8,
    text_heads: int = 8,
    proj_dim: int = 256,
    pad_token_id: int = 0,
) -> NanoClip:
    """Convenience factory that builds a NanoClip from hyperparameter scalars."""
    image_encoder = NanoViT(
        img_size=img_size,
        patch_size=patch_size,
        embed_dim=image_embed_dim,
        depth=image_depth,
        num_heads=image_heads,
        proj_dim=proj_dim,
    )
    text_encoder = NanoTextEncoder(
        vocab_size=vocab_size,
        max_len=max_len,
        embed_dim=text_embed_dim,
        depth=text_depth,
        num_heads=text_heads,
        proj_dim=proj_dim,
        pad_token_id=pad_token_id,
    )
    return NanoClip(image_encoder, text_encoder)
