"""NanoTextEncoder: lightweight Transformer text encoder (~9.8M params).

Architecture:
  - Vocabulary: 32,000 BPE tokens (via tiktoken cl100k_base)
  - Max length: 77 tokens (like CLIP)
  - Embedding dim: 256, depth: 2, heads: 4, MLP ratio: 4
  - CLS token aggregation → projection head (256 → 128)
  - Flash Attention via F.scaled_dot_product_attention
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class TextAttention(nn.Module):
    """Multi-head self-attention for text with Flash Attention + padding mask support."""

    def __init__(self, dim: int, num_heads: int = 4) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)

        # Convert key_padding_mask (True=PAD) → SDPA bool attn_mask (True=attend)
        attn_mask: torch.Tensor | None = None
        if key_padding_mask is not None:
            attn_mask = ~key_padding_mask.unsqueeze(1).unsqueeze(2)  # (B, 1, 1, N)

        x = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        x = x.transpose(1, 2).reshape(B, N, C)
        return self.proj(x)


class TextMLP(nn.Module):
    def __init__(self, dim: int, mlp_ratio: int = 4) -> None:
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class TextTransformerBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int = 4, mlp_ratio: int = 4) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = TextAttention(dim, num_heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = TextMLP(dim, mlp_ratio)

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), key_padding_mask)
        x = x + self.mlp(self.norm2(x))
        return x


class NanoTextEncoder(nn.Module):
    """NanoTextEncoder: Transformer text encoder, ~9.8M params.

    Encodes tokenized text sequences using a CLS token. Output is an L2-normalized
    projection into a shared embedding space for contrastive learning.

    Args:
        vocab_size: Vocabulary size (default 32000).
        max_len: Maximum sequence length including CLS (default 77).
        embed_dim: Transformer hidden dimension (default 256).
        depth: Number of transformer layers (default 2).
        num_heads: Number of attention heads (default 4).
        mlp_ratio: MLP hidden-dim multiplier (default 4).
        proj_dim: Output projection dimension (default 128).
        pad_token_id: Token ID used for padding; masked in attention (default 0).
    """

    def __init__(
        self,
        vocab_size: int = 32000,
        max_len: int = 77,
        embed_dim: int = 256,
        depth: int = 2,
        num_heads: int = 4,
        mlp_ratio: int = 4,
        proj_dim: int = 128,
        pad_token_id: int = 0,
    ) -> None:
        super().__init__()
        self.pad_token_id = pad_token_id
        self.token_embed = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_token_id)
        self.pos_embed = nn.Embedding(max_len, embed_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))

        self.blocks = nn.ModuleList([TextTransformerBlock(embed_dim, num_heads, mlp_ratio) for _ in range(depth)])
        self.norm = nn.LayerNorm(embed_dim)
        self.proj = nn.Linear(embed_dim, proj_dim, bias=False)

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.token_embed.weight, std=0.02)
        nn.init.trunc_normal_(self.pos_embed.weight, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        Args:
            input_ids: (B, L) integer token ids, padded with pad_token_id.
        Returns:
            (B, proj_dim) L2-normalized embeddings.
        """
        B, L = input_ids.shape
        device = input_ids.device

        positions = torch.arange(L, device=device).unsqueeze(0)
        x = self.token_embed(input_ids) + self.pos_embed(positions)

        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1)

        # Padding mask: True where token is pad (skip CLS position)
        pad_mask = torch.zeros(B, L + 1, dtype=torch.bool, device=device)
        pad_mask[:, 1:] = input_ids == self.pad_token_id

        for block in self.blocks:
            x = block(x, key_padding_mask=pad_mask)

        x = self.norm(x)
        cls_out = x[:, 0]  # CLS token
        return self.proj(cls_out)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


class TextMLP(nn.Module):
    def __init__(self, dim: int, mlp_ratio: int = 4) -> None:
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class TextTransformerBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int = 8, mlp_ratio: int = 4) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = TextAttention(dim, num_heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = TextMLP(dim, mlp_ratio)

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), key_padding_mask)
        x = x + self.mlp(self.norm2(x))
        return x


class NanoTextEncoder(nn.Module):
    """NanoTextEncoder: Transformer text encoder, ~14.58M params.

    Encodes tokenized text sequences using a CLS token. Output is an L2-normalized
    projection into a shared embedding space for contrastive learning.

    Args:
        vocab_size: Vocabulary size (default 32000).
        max_len: Maximum sequence length including CLS (default 77).
        embed_dim: Transformer hidden dimension (default 256).
        depth: Number of transformer layers (default 8).
        num_heads: Number of attention heads (default 8).
        mlp_ratio: MLP hidden-dim multiplier (default 4).
        proj_dim: Output projection dimension (default 256).
        pad_token_id: Token ID used for padding; masked in attention (default 0).
    """

    def __init__(
        self,
        vocab_size: int = 32000,
        max_len: int = 77,
        embed_dim: int = 256,
        depth: int = 8,
        num_heads: int = 8,
        mlp_ratio: int = 4,
        proj_dim: int = 256,
        pad_token_id: int = 0,
    ) -> None:
        super().__init__()
        self.pad_token_id = pad_token_id
        self.token_embed = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_token_id)
        self.pos_embed = nn.Embedding(max_len, embed_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))

        self.blocks = nn.ModuleList([TextTransformerBlock(embed_dim, num_heads, mlp_ratio) for _ in range(depth)])
        self.norm = nn.LayerNorm(embed_dim)
        self.proj = nn.Linear(embed_dim, proj_dim, bias=False)

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.token_embed.weight, std=0.02)
        nn.init.trunc_normal_(self.pos_embed.weight, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        Args:
            input_ids: (B, L) integer token ids, padded with pad_token_id.
        Returns:
            (B, proj_dim) L2-normalized embeddings.
        """
        B, L = input_ids.shape
        device = input_ids.device

        positions = torch.arange(L, device=device).unsqueeze(0)
        x = self.token_embed(input_ids) + self.pos_embed(positions)

        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1)

        # Padding mask: True where token is pad (skip CLS position)
        pad_mask = torch.zeros(B, L + 1, dtype=torch.bool, device=device)
        pad_mask[:, 1:] = input_ids == self.pad_token_id

        for block in self.blocks:
            x = block(x, key_padding_mask=pad_mask)

        x = self.norm(x)
        cls_out = x[:, 0]  # CLS token
        return self.proj(cls_out)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
