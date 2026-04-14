"""CC12MDataset: PyTorch Dataset for CC12M image-caption pairs.

Reads captions from ``captions.jsonl`` and loads images from the ``224/``
directory. Each sample is a (image_tensor, token_ids) pair.

Expected directory layout (matches the existing pipeline output):
  <data_root>/
    224/                  # 224×224 JPEG images
      000536746.jpg
      ...
    captions.jsonl        # {"image": "<fname>", "caption": "<text>"}
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Callable

import torch
from PIL import Image, UnidentifiedImageError
from torch.utils.data import Dataset


class CC12MDataset(Dataset):
    """Dataset that streams (image, token_ids) pairs from CC12M.

    Args:
        data_root: Path to the CC12M data folder (contains ``224/`` and
            ``captions.jsonl``).
        tokenizer: Callable that maps a caption string to a (max_len,) int64
            tensor.
        transform: Image transform applied to each PIL image.
        split: One of ``"train"``, ``"val"``, or ``"test"``.
        train_frac: Fraction of data for the training split (default 0.9).
        val_frac: Fraction of data for the validation split (default 0.05).
        seed: Random seed for reproducible splitting (default 42).
        captions_file: Name of the captions file (default ``captions.jsonl``).
        images_dir: Subdirectory name containing JPEG images (default ``224``).
    """

    def __init__(
        self,
        data_root: str | Path,
        tokenizer: Callable[[str], torch.Tensor],
        transform: Callable | None = None,
        split: str = "train",
        train_frac: float = 0.9,
        val_frac: float = 0.05,
        seed: int = 42,
        captions_file: str = "captions.jsonl",
        images_dir: str = "224",
    ) -> None:
        self.data_root = Path(data_root)
        self.images_dir = self.data_root / images_dir
        self.tokenizer = tokenizer
        self.transform = transform

        all_records = self._load_captions(self.data_root / captions_file)
        self.records = self._split(all_records, split, train_frac, val_frac, seed)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _load_captions(path: Path) -> list[dict]:
        records = []
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        return records

    @staticmethod
    def _split(
        records: list[dict],
        split: str,
        train_frac: float,
        val_frac: float,
        seed: int,
    ) -> list[dict]:
        import random

        rng = random.Random(seed)
        indices = list(range(len(records)))
        rng.shuffle(indices)

        n = len(indices)
        n_train = int(n * train_frac)
        n_val = int(n * val_frac)

        if split == "train":
            chosen = indices[:n_train]
        elif split == "val":
            chosen = indices[n_train : n_train + n_val]
        elif split == "test":
            chosen = indices[n_train + n_val :]
        else:
            raise ValueError(f"Unknown split '{split}'. Expected 'train', 'val', or 'test'.")

        return [records[i] for i in chosen]

    # ------------------------------------------------------------------
    # Dataset interface
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor] | None:
        record = self.records[idx]
        img_path = self.images_dir / record["image"]
        caption = record["caption"]

        try:
            image = Image.open(img_path).convert("RGB")
        except (FileNotFoundError, UnidentifiedImageError, OSError):
            return None  # collate_fn filters these out

        if self.transform is not None:
            image = self.transform(image)

        token_ids = self.tokenizer(caption)
        return image, token_ids


def collate_fn(batch: list) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Filter None entries (broken images) and stack into tensors."""
    batch = [item for item in batch if item is not None]
    if not batch:
        return None
    images, token_ids = zip(*batch)
    return torch.stack(images), torch.stack(token_ids)
