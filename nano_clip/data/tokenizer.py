"""BPE tokenizer wrapper using tiktoken for NanoClip text encoding.

Uses tiktoken's cl100k_base encoding (GPT-4 tokenizer). We keep the full
100K vocabulary in the model OR use a fixed-size mapping. Here we use the
raw cl100k_base token ids clamped to a ``vocab_size`` window (32,000) so
the embedding table stays small. Tokens with id >= vocab_size are mapped to
the [UNK] id (1).

Special token layout (index within 32,000 vocab):
  0  = [PAD]
  1  = [UNK]
  2  = [BOS]  (start of text)
  3  = [EOS]  (end of text)
"""

from __future__ import annotations

import torch


class NanoTokenizer:
    """Wraps tiktoken cl100k_base encoding for contrastive text training.

    Args:
        vocab_size: Maximum token id to keep (default 32000). Ids >= vocab_size
            are remapped to UNK (1).
        max_len: Maximum output length INCLUDING BOS and EOS tokens (default 77).
    """

    PAD_ID = 0
    UNK_ID = 1
    BOS_ID = 2
    EOS_ID = 3
    _OFFSET = 4  # first real tiktoken token starts at this index

    def __init__(self, vocab_size: int = 32000, max_len: int = 77) -> None:
        try:
            import tiktoken
        except ImportError as exc:
            raise ImportError("tiktoken is required: pip install tiktoken") from exc

        self.vocab_size = vocab_size
        self.max_len = max_len
        self._enc = tiktoken.get_encoding("cl100k_base")

    def encode(self, text: str) -> list[int]:
        """Encode text to a list of raw token ids (no BOS/EOS, no padding)."""
        raw = self._enc.encode(text, disallowed_special=())
        # Map into our vocab by offsetting and clamping
        return [self._remap(t) for t in raw]

    def _remap(self, raw_id: int) -> int:
        mapped = raw_id + self._OFFSET
        return mapped if mapped < self.vocab_size else self.UNK_ID

    def decode(self, ids: list[int] | "torch.Tensor") -> str:
        """Decode token ids back to text, stripping special tokens."""
        if isinstance(ids, torch.Tensor):
            ids = ids.tolist()
        raw_ids = []
        for i in ids:
            if i in (self.PAD_ID, self.BOS_ID, self.EOS_ID, self.UNK_ID):
                continue
            raw = i - self._OFFSET
            if raw >= 0:
                raw_ids.append(raw)
        return self._enc.decode(raw_ids)

    def __call__(self, text: str) -> torch.Tensor:
        """Encode text to a padded (max_len,) int64 tensor with BOS and EOS."""
        ids = self.encode(text)
        # Truncate to leave room for BOS + EOS
        ids = ids[: self.max_len - 2]
        ids = [self.BOS_ID] + ids + [self.EOS_ID]
        # Pad with PAD_ID
        padding = self.max_len - len(ids)
        ids = ids + [self.PAD_ID] * padding
        return torch.tensor(ids, dtype=torch.long)
