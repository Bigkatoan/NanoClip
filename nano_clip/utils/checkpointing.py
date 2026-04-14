"""Checkpoint save/load utilities for NanoClip."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch.optim import Optimizer

from nano_clip.models.clip import NanoClip


def save_checkpoint(
    path: str | Path,
    model: NanoClip,
    optimizer: Optimizer,
    epoch: int,
    global_step: int,
    config: dict[str, Any],
) -> None:
    """Save a training checkpoint.

    Saves model state dict, optimizer state dict, epoch number, global step,
    and the training config for reproducibility.
    """
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "epoch": epoch,
            "global_step": global_step,
            "config": config,
        },
        path,
    )


def load_checkpoint(
    path: str | Path,
    model: NanoClip,
    optimizer: Optimizer | None = None,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Load a checkpoint into an existing model (and optionally optimizer).

    Args:
        path: Path to the ``.pt`` checkpoint file.
        model: Model to load weights into (in-place).
        optimizer: If provided, optimizer state is restored.
        device: Device to map tensors to (defaults to CPU if not specified).

    Returns:
        The full checkpoint dict (includes epoch, global_step, config).
    """
    map_location = device or torch.device("cpu")
    state = torch.load(path, map_location=map_location, weights_only=False)
    model.load_state_dict(state["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in state:
        optimizer.load_state_dict(state["optimizer_state_dict"])
    return state
