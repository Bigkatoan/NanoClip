"""Model summary display for NanoClip using rich tables."""

from __future__ import annotations

import torch
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich import box

from nano_clip.models.clip import NanoClip

_console = Console(highlight=False)


def _fmt(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1e6:.2f}M"
    if n >= 1_000:
        return f"{n / 1e3:.1f}K"
    return str(n)


def _count(module: torch.nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def print_model_summary(model: NanoClip, img_size: int = 224, max_len: int = 77) -> None:
    """Print a rich parameter-count summary table to the terminal."""
    img_enc = model.image_encoder
    txt_enc = model.text_encoder

    t = Table(
        box=box.ROUNDED, show_header=True, header_style="bold white",
        title="[bold]NanoClip — Model Summary[/bold]", title_style="bold blue",
        caption=None, show_edge=True, pad_edge=True,
    )
    t.add_column("Component", style="cyan", no_wrap=True, min_width=40)
    t.add_column("Params", style="yellow bold", justify="right", min_width=10)

    rows = [
        ("NanoViT  — patch_embed",            _count(img_enc.patch_embed)),
        ("NanoViT  — pos_embed + cls_token",  img_enc.pos_embed.numel() + img_enc.cls_token.numel()),
        ("NanoViT  — transformer blocks",     sum(_count(b) for b in img_enc.blocks)),
        ("NanoViT  — norm + proj",            _count(img_enc.norm) + _count(img_enc.proj)),
        ("NanoText — token_embed + pos_embed",_count(txt_enc.token_embed) + _count(txt_enc.pos_embed)),
        ("NanoText — cls_token",              txt_enc.cls_token.numel()),
        ("NanoText — transformer blocks",     sum(_count(b) for b in txt_enc.blocks)),
        ("NanoText — norm + proj",            _count(txt_enc.norm) + _count(txt_enc.proj)),
        ("log_temperature",                   model.log_temperature.numel()),
    ]

    for name, n in rows:
        t.add_row(name, _fmt(n))

    t.add_section()
    t.add_row("[bold]NanoViT  total[/bold]",          f"[bold green]{_fmt(_count(img_enc))}[/bold green]")
    t.add_row("[bold]NanoTextEncoder total[/bold]",   f"[bold green]{_fmt(_count(txt_enc))}[/bold green]")
    t.add_row("[bold magenta]NanoClip TOTAL[/bold magenta]", f"[bold magenta]{_fmt(_count(model))}[/bold magenta]")

    _console.print(t)

    # Try torchinfo for detailed layer table
    try:
        import torchinfo

        device = next(model.parameters()).device
        dummy_img = torch.zeros(1, 3, img_size, img_size, device=device)
        dummy_ids = torch.zeros(1, max_len, dtype=torch.long, device=device)

        _console.rule("[bold cyan]torchinfo — NanoViT[/bold cyan]")
        torchinfo.summary(
            img_enc,
            input_data=dummy_img,
            col_names=["input_size", "output_size", "num_params"],
            depth=3,
            verbose=1,
        )
        _console.rule("[bold cyan]torchinfo — NanoTextEncoder[/bold cyan]")
        torchinfo.summary(
            txt_enc,
            input_data=dummy_ids,
            col_names=["input_size", "output_size", "num_params"],
            depth=3,
            verbose=1,
        )
        _console.rule()
    except ImportError:
        _console.print("[dim]  (install torchinfo for a detailed layer table)[/dim]")
    _console.print()
