"""NanoClip training loop with mixed precision, gradient accumulation,
and rich terminal logging (progress bars + metric tables + epoch plots)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from rich.console import Console
from rich.table import Table
from rich.progress import (
    Progress, SpinnerColumn, BarColumn, TextColumn,
    TimeElapsedColumn, TimeRemainingColumn, MofNCompleteColumn,
)
from rich.panel import Panel
from rich import box
import plotext as plt

from nano_clip.models.clip import NanoClip
from nano_clip.training.loss import info_nce_loss
from nano_clip.training.scheduler import cosine_with_warmup
from nano_clip.utils.checkpointing import save_checkpoint, load_checkpoint
from nano_clip.utils.metrics import compute_retrieval_metrics

# ImageNet normalisation constants for denormalising saved images
_IMG_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
_IMG_STD  = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

_console = Console(highlight=False)


# ---------------------------------------------------------------------------
# Terminal logger — rich tables + progress bars + plotext epoch charts
# ---------------------------------------------------------------------------

class _TerminalLogger:
    """Logs training metrics as rich tables and plotext charts to the terminal."""

    def __init__(self, log_every: int) -> None:
        self.log_every = log_every
        self._step_table: Table | None = None
        self._rows_since_header = 0
        self._HEADER_EVERY = 20  # reprint column headers every N rows

        # History for epoch plots
        self._epochs:      list[int]   = []
        self._train_losses: list[float] = []
        self._val_losses:   list[float] = []
        self._i2t_r1:      list[float] = []
        self._t2i_r1:      list[float] = []
        self._i2t_r5:      list[float] = []
        self._t2i_r5:      list[float] = []

    # ── step table ──────────────────────────────────────────────────────────

    def _make_step_table(self) -> Table:
        t = Table(box=box.SIMPLE_HEAD, show_header=True, header_style="bold cyan",
                  pad_edge=False, show_edge=False)
        t.add_column("step",   style="dim",         justify="right", width=8)
        t.add_column("ep",     style="dim",         justify="right", width=4)
        t.add_column("loss",   style="bold yellow", justify="right", width=8)
        t.add_column("lr",     style="green",       justify="right", width=10)
        t.add_column("temp",   style="cyan",        justify="right", width=6)
        t.add_column("gnorm",  style="magenta",     justify="right", width=7)
        t.add_column("gpu MB", style="blue",        justify="right", width=8)
        t.add_column("samp/s", style="white",       justify="right", width=8)
        return t

    def log_step(self, step: int, epoch: int, metrics: dict[str, float]) -> None:
        if self._step_table is None or self._rows_since_header >= self._HEADER_EVERY:
            if self._step_table is not None:
                _console.print(self._step_table)
            self._step_table = self._make_step_table()
            self._rows_since_header = 0

        self._step_table.add_row(
            str(step),
            str(epoch),
            f"{metrics.get('train/loss', 0):.4f}",
            f"{metrics.get('train/lr', 0):.2e}",
            f"{metrics.get('train/temperature', 0):.3f}",
            f"{metrics.get('train/grad_norm', 0):.3f}",
            f"{metrics.get('train/gpu_mem_mb', 0):.0f}",
            f"{metrics.get('train/samples_per_sec', 0):.0f}",
        )
        self._rows_since_header += 1

    def flush_step_table(self) -> None:
        if self._step_table is not None and self._rows_since_header > 0:
            _console.print(self._step_table)
            self._step_table = None
            self._rows_since_header = 0

    # ── epoch summary ───────────────────────────────────────────────────────

    def log_epoch(self, epoch: int, train_loss: float, val_metrics: dict[str, float] | None) -> None:
        self.flush_step_table()

        # Accumulate history
        self._epochs.append(epoch)
        self._train_losses.append(train_loss)
        if val_metrics:
            self._val_losses.append(val_metrics.get("val/loss", 0.0))
            self._i2t_r1.append(val_metrics.get("val/r1_i2t", 0.0))
            self._t2i_r1.append(val_metrics.get("val/r1_t2i", 0.0))
            self._i2t_r5.append(val_metrics.get("val/r5_i2t", 0.0))
            self._t2i_r5.append(val_metrics.get("val/r5_t2i", 0.0))

        # Metrics table
        t = Table(box=box.ROUNDED, show_header=True, header_style="bold white",
                  title=f"[bold]Epoch {epoch}[/bold]", title_style="bold green")
        t.add_column("metric", style="cyan", width=18)
        t.add_column("value",  style="yellow bold", justify="right", width=10)
        t.add_row("train loss", f"{train_loss:.4f}")
        if val_metrics:
            t.add_row("val loss",   f"{val_metrics.get('val/loss', 0):.4f}")
            t.add_row("i2t  R@1",  f"{val_metrics.get('val/r1_i2t', 0):.3f}")
            t.add_row("i2t  R@5",  f"{val_metrics.get('val/r5_i2t', 0):.3f}")
            t.add_row("i2t  R@10", f"{val_metrics.get('val/r10_i2t', 0):.3f}")
            t.add_row("t2i  R@1",  f"{val_metrics.get('val/r1_t2i', 0):.3f}")
            t.add_row("t2i  R@5",  f"{val_metrics.get('val/r5_t2i', 0):.3f}")
            t.add_row("t2i  R@10", f"{val_metrics.get('val/r10_t2i', 0):.3f}")
        _console.print(t)

        # Epoch visualization (plotext — pure terminal)
        self._plot_curves()

    def _plot_curves(self) -> None:
        """Draw loss + retrieval curves in the terminal using plotext."""
        eps = self._epochs
        if len(eps) < 1:
            return

        has_val = len(self._val_losses) == len(eps)

        # Two subplots side by side; fall back to single plot if only 1 panel fits
        cols = 2 if has_val else 1
        plt.clf()
        plt.plotsize(None, 18)       # auto width, 18 lines tall
        plt.subplots(1, cols)

        # ── Left: Loss curves ────────────────────────────────────────────────
        plt.subplot(1, 1)
        plt.title("Loss")
        plt.xlabel("epoch")
        plt.plot(eps, self._train_losses, label="train", color="yellow+")
        if has_val:
            plt.plot(eps, self._val_losses, label="val", color="cyan+")
        plt.xaxes(True)
        plt.yaxes(True)

        # ── Right: Retrieval R@1 / R@5 ──────────────────────────────────────
        if has_val:
            plt.subplot(1, 2)
            plt.title("Retrieval R@k")
            plt.xlabel("epoch")
            plt.plot(eps, self._i2t_r1, label="i2t R@1", color="green+")
            plt.plot(eps, self._t2i_r1, label="t2i R@1", color="magenta+")
            plt.plot(eps, self._i2t_r5, label="i2t R@5", color="green")
            plt.plot(eps, self._t2i_r5, label="t2i R@5", color="magenta")
            plt.xaxes(True)
            plt.yaxes(True)

        plt.show()

    # ── misc ────────────────────────────────────────────────────────────────

    def log_checkpoint(self, path: Path) -> None:
        _console.print(f"[bold green]✓ checkpoint[/bold green] → [dim]{path}[/dim]")

    def close(self) -> None:
        self.flush_step_table()


class Trainer:
    """Manages the NanoClip training loop.

    Supports:
    - Gradient accumulation (effective_batch = batch_size × accum_steps)
    - Mixed precision (bf16 / fp16)
    - Rich terminal logging (progress bars + metric tables)
    - GPU memory, grad norm, lr, temperature tracking
    - Checkpoint save / resume

    Args:
        model: NanoClip model.
        train_loader: DataLoader for the training split.
        val_loader: DataLoader for the validation split.
        config: Dict of training hyperparameters (from ``nano_clip.toml``).
        output_dir: Where checkpoints are written.
        device: ``torch.device`` (defaults to CUDA if available).
        use_amp: Enable automatic mixed precision (default True).
    """

    def __init__(
        self,
        model: NanoClip,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: dict[str, Any],
        output_dir: str | Path,
        device: torch.device | None = None,
        use_amp: bool = True,
        tokenizer: Any | None = None,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.device = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.use_amp = use_amp and self.device.type == "cuda"
        self.accum_steps = max(1, config.get("gradient_accumulation_steps", 1))
        self.tokenizer = tokenizer   # optional; used for val sample decoding

        amp_dtype_str = config.get("amp_dtype", "bf16")
        self._amp_dtype = torch.bfloat16 if amp_dtype_str == "bf16" else torch.float16
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp and amp_dtype_str == "fp16")

        self.optimizer = self._build_optimizer()

        # Scheduler counts *optimizer steps* (= loader steps / accum_steps)
        optimizer_steps_per_epoch = max(1, len(train_loader) // self.accum_steps)
        total_optim_steps = optimizer_steps_per_epoch * config.get("epochs", 30)
        warmup_steps = int(total_optim_steps * config.get("warmup_fraction", 0.05))
        self.scheduler = cosine_with_warmup(self.optimizer, warmup_steps, total_optim_steps)

        log_every = config.get("log_every_steps", 50)
        self.logger = _TerminalLogger(log_every=log_every)

        self.global_step = 0       # counts optimizer updates
        self.start_epoch = 0

    def _build_optimizer(self) -> torch.optim.Optimizer:
        cfg = self.config
        decay_params, no_decay_params = [], []
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if param.ndim <= 1 or name.endswith(".bias"):
                no_decay_params.append(param)
            else:
                decay_params.append(param)
        param_groups = [
            {"params": decay_params, "weight_decay": cfg.get("weight_decay", 0.1)},
            {"params": no_decay_params, "weight_decay": 0.0},
        ]
        return torch.optim.AdamW(
            param_groups,
            lr=cfg.get("lr", 1e-3),
            betas=(cfg.get("beta1", 0.9), cfg.get("beta2", 0.98)),
            eps=cfg.get("eps", 1e-6),
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def resume(self, checkpoint_path: str | Path) -> None:
        """Load a checkpoint and restore model / optimizer / step / epoch."""
        state = load_checkpoint(checkpoint_path, self.model, self.optimizer, self.device)
        self.global_step = state.get("global_step", 0)
        self.start_epoch = state.get("epoch", 0) + 1
        _console.print(
            f"[bold green]↩ resumed[/bold green] epoch=[cyan]{self.start_epoch - 1}[/cyan]  "
            f"global_step=[cyan]{self.global_step}[/cyan]"
        )

    def fit(self) -> None:
        """Run the full training loop."""
        epochs = self.config.get("epochs", 30)
        log_every = self.config.get("log_every_steps", 50)
        val_every = self.config.get("val_every_epochs", 1)
        save_every = self.config.get("save_every_epochs", 5)
        steps_per_epoch = max(1, len(self.train_loader) // self.accum_steps)

        with Progress(
            SpinnerColumn(),
            TextColumn("[bold cyan]{task.description}"),
            BarColumn(bar_width=40),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
            console=_console,
            transient=False,
            refresh_per_second=4,
        ) as progress:
            epoch_task = progress.add_task(
                f"epochs 0/{epochs}", total=epochs - self.start_epoch
            )
            step_task = progress.add_task("steps", total=steps_per_epoch, visible=False)

            for epoch in range(self.start_epoch, epochs):
                progress.update(
                    epoch_task,
                    description=f"epoch {epoch + 1}/{epochs}",
                )
                progress.reset(step_task, total=steps_per_epoch, visible=True, completed=0,
                               description=f"ep {epoch + 1} steps")

                train_loss = self._train_epoch(epoch, log_every, progress, step_task)

                val_metrics: dict[str, float] | None = None
                if (epoch + 1) % val_every == 0:
                    progress.update(step_task, description="validating…", visible=True)
                    val_loss, metrics, sample_data = self._val_epoch()
                    val_metrics = {
                        "val/loss":    val_loss,
                        "val/r1_i2t":  metrics.get("i2t_r1",  0.0),
                        "val/r5_i2t":  metrics.get("i2t_r5",  0.0),
                        "val/r10_i2t": metrics.get("i2t_r10", 0.0),
                        "val/r1_t2i":  metrics.get("t2i_r1",  0.0),
                        "val/r5_t2i":  metrics.get("t2i_r5",  0.0),
                        "val/r10_t2i": metrics.get("t2i_r10", 0.0),
                    }
                    if sample_data is not None:
                        self._save_val_samples(epoch + 1, sample_data)

                self.logger.log_epoch(epoch, train_loss, val_metrics)

                if (epoch + 1) % save_every == 0 or epoch == epochs - 1:
                    ckpt = self.output_dir / f"checkpoint_epoch{epoch:03d}.pt"
                    save_checkpoint(ckpt, self.model, self.optimizer, epoch, self.global_step, self.config)
                    self.logger.log_checkpoint(ckpt)

                progress.advance(epoch_task)

        self.logger.close()
        _console.print(Panel("[bold green]Training complete ✓[/bold green]", expand=False))

    # ------------------------------------------------------------------
    # Private methods
    # ------------------------------------------------------------------

    def _gpu_mem_mb(self) -> float:
        if self.device.type == "cuda":
            return torch.cuda.memory_allocated(self.device) / 1024 ** 2
        return 0.0

    def _train_epoch(self, epoch: int, log_every: int, progress: Progress, step_task: Any) -> float:
        self.model.train()
        total_loss = 0.0
        accum_loss = 0.0
        t0 = time.time()

        self.optimizer.zero_grad(set_to_none=True)

        for micro_step, batch in enumerate(self.train_loader):
            if batch is None:
                continue
            images, input_ids = batch
            images = images.to(self.device, non_blocking=True)
            input_ids = input_ids.to(self.device, non_blocking=True)

            with torch.autocast(device_type=self.device.type, dtype=self._amp_dtype, enabled=self.use_amp):
                img_emb, txt_emb, temp = self.model(images, input_ids)
                loss = info_nce_loss(img_emb, txt_emb, temp) / self.accum_steps

            self.scaler.scale(loss).backward()
            accum_loss += loss.item()

            is_update_step = (micro_step + 1) % self.accum_steps == 0

            if is_update_step:
                self.scaler.unscale_(self.optimizer)
                grad_norm = nn.utils.clip_grad_norm_(
                    self.model.parameters(), max_norm=self.config.get("grad_clip", 1.0)
                ).item()
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.scheduler.step()
                self.optimizer.zero_grad(set_to_none=True)

                total_loss += accum_loss
                self.global_step += 1
                progress.advance(step_task)

                if self.global_step % log_every == 0:
                    lr = self.optimizer.param_groups[0]["lr"]
                    elapsed = time.time() - t0
                    samples_per_sec = (
                        log_every * self.accum_steps * images.shape[0]
                    ) / max(elapsed, 1e-6)
                    self.logger.log_step(self.global_step, epoch, {
                        "train/loss":         accum_loss * self.accum_steps,
                        "train/lr":           lr,
                        "train/temperature":  self.model.temperature.item(),
                        "train/grad_norm":    grad_norm,
                        "train/gpu_mem_mb":   self._gpu_mem_mb(),
                        "train/samples_per_sec": samples_per_sec,
                    })
                    t0 = time.time()

                accum_loss = 0.0

        return total_loss / max(1, len(self.train_loader) // self.accum_steps)

    @torch.no_grad()
    def _val_epoch(self) -> tuple[float, dict, dict | None]:
        """Run validation. Returns (val_loss, retrieval_metrics, sample_data).

        Loss is computed over the full val set. Retrieval metrics are computed
        on a random subset of at most ``val_retrieval_samples`` items to avoid
        building an N×N similarity matrix that OOMs on large val sets.

        ``sample_data`` holds CPU tensors for the first ``n_val_samples`` items
        for qualitative inspection (images + captions + embeddings).
        """
        self.model.eval()
        n_save = self.config.get("n_val_samples", 8)
        # Cap retrieval computation to avoid N×N OOM (e.g. 210K² = 176 GB)
        retrieval_cap = self.config.get("val_retrieval_samples", 5000)

        all_img_emb: list[torch.Tensor] = []
        all_txt_emb: list[torch.Tensor] = []
        total_loss = 0.0
        n_batches = 0
        n_retrieval_collected = 0   # how many samples stored for retrieval

        # CPU copies of first n_save images + ids (collected BEFORE GPU move)
        sample_images_list:   list[torch.Tensor] = []
        sample_ids_list:      list[torch.Tensor] = []
        sample_img_emb_list:  list[torch.Tensor] = []
        sample_txt_emb_list:  list[torch.Tensor] = []
        n_collected = 0

        for batch in self.val_loader:
            if batch is None:
                continue
            images_cpu, ids_cpu = batch   # still on CPU from DataLoader
            images = images_cpu.to(self.device, non_blocking=True)
            input_ids = ids_cpu.to(self.device, non_blocking=True)

            with torch.autocast(device_type=self.device.type, dtype=self._amp_dtype, enabled=self.use_amp):
                img_emb, txt_emb, temp = self.model(images, input_ids)
                loss = info_nce_loss(img_emb, txt_emb, temp)

            total_loss += loss.item()
            n_batches += 1
            img_emb_cpu = img_emb.float().cpu()
            txt_emb_cpu = txt_emb.float().cpu()

            # Only accumulate embeddings up to retrieval_cap to bound memory
            if n_retrieval_collected < retrieval_cap:
                take_r = min(retrieval_cap - n_retrieval_collected, img_emb_cpu.shape[0])
                all_img_emb.append(img_emb_cpu[:take_r])
                all_txt_emb.append(txt_emb_cpu[:take_r])
                n_retrieval_collected += take_r

            # Collect qualitative sample data for the first n_save items
            if n_collected < n_save:
                take = min(n_save - n_collected, images_cpu.shape[0])
                sample_images_list.append(images_cpu[:take].float())
                sample_ids_list.append(ids_cpu[:take])
                sample_img_emb_list.append(img_emb_cpu[:take])
                sample_txt_emb_list.append(txt_emb_cpu[:take])
                n_collected += take

        if n_batches == 0:
            return 0.0, {}, None

        all_img_emb_t = torch.cat(all_img_emb)   # (≤retrieval_cap, D)
        all_txt_emb_t = torch.cat(all_txt_emb)
        metrics = compute_retrieval_metrics(all_img_emb_t, all_txt_emb_t)

        sample_data: dict | None = None
        if n_collected > 0:
            sample_data = {
                "all_img_emb":    all_img_emb_t,
                "all_txt_emb":    all_txt_emb_t,
                "sample_images":  torch.cat(sample_images_list),   # (K, C, H, W)
                "sample_ids":     torch.cat(sample_ids_list),       # (K, max_len)
                "sample_img_emb": torch.cat(sample_img_emb_list),  # (K, D)
                "sample_txt_emb": torch.cat(sample_txt_emb_list),  # (K, D)
            }

        n = max(1, n_batches)
        return total_loss / n, metrics, sample_data


    # ------------------------------------------------------------------
    # Val sample saving
    # ------------------------------------------------------------------

    def _save_val_samples(self, epoch: int, sample_data: dict) -> None:
        """Save sample images + retrieval report for qualitative inspection.

        Creates ``{output_dir}/samples/epoch_{N:03d}/`` with:
          * ``sample_NN.png``  — denormalised input image
          * ``report.txt``     — GT caption + i2t top-3 + t2i GT rank
        """
        try:
            from PIL import Image as PILImage
        except ImportError:
            _console.print("[yellow]⚠ pillow not installed — skipping val sample save[/yellow]")
            return

        save_dir = self.output_dir / "samples" / f"epoch_{epoch:03d}"
        save_dir.mkdir(parents=True, exist_ok=True)

        sample_images:  torch.Tensor = sample_data["sample_images"]   # (K, C, H, W)
        sample_ids:     torch.Tensor = sample_data["sample_ids"]       # (K, max_len)
        sample_img_emb: torch.Tensor = sample_data["sample_img_emb"]  # (K, D)
        sample_txt_emb: torch.Tensor = sample_data["sample_txt_emb"]  # (K, D)
        all_img_emb:    torch.Tensor = sample_data["all_img_emb"]     # (N, D)
        all_txt_emb:    torch.Tensor = sample_data["all_txt_emb"]     # (N, D)
        K = sample_images.shape[0]

        # Similarity matrices (float32 for safety)
        i2t_sim = (sample_img_emb.float() @ all_txt_emb.float().T)    # (K, N)
        t2i_sim = (sample_txt_emb.float() @ all_img_emb.float().T)    # (K, N)

        report_lines: list[str] = [
            f"NanoClip Validation Samples — Epoch {epoch}",
            f"Saved to: {save_dir}",
            "=" * 60,
            "",
        ]

        for i in range(K):
            # ── save image ───────────────────────────────────────────
            img_t = sample_images[i].cpu()
            img_t = (img_t * _IMG_STD + _IMG_MEAN).clamp(0.0, 1.0)
            img_arr = (img_t.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
            img_path = save_dir / f"sample_{i:02d}.png"
            PILImage.fromarray(img_arr).save(img_path)

            # ── decode ground-truth caption ──────────────────────────
            if self.tokenizer is not None:
                gt_caption = self.tokenizer.decode(sample_ids[i])
            else:
                gt_caption = f"<ids: {sample_ids[i][:8].tolist()}…>"

            # ── i2t: top-3 text retrievals for this image ───────────
            scores_i2t, top_idx_i2t = i2t_sim[i].topk(min(3, all_txt_emb.shape[0]))
            i2t_lines = []
            for rank, (idx, sc) in enumerate(zip(top_idx_i2t.tolist(), scores_i2t.tolist()), 1):
                is_gt = (idx == i)
                marker = "★ GT" if is_gt else "   "
                if self.tokenizer is not None and idx < K:
                    cand = self.tokenizer.decode(sample_ids[idx])
                elif self.tokenizer is not None:
                    # Can't decode captions outside sample set without storing them
                    cand = f"<val item {idx}>"
                else:
                    cand = f"<val item {idx}>"
                i2t_lines.append(f"  {rank}. [{marker}] {cand[:80]}  ({sc:.4f})")

            # ── t2i: rank of GT image for this query text ────────────
            sorted_t2i = t2i_sim[i].argsort(descending=True).tolist()
            gt_rank_t2i = sorted_t2i.index(i) + 1 if i in sorted_t2i else -1

            report_lines += [
                f"── Sample {i:02d} ({'sample_' + str(i).zfill(2) + '.png'}) ──",
                f"  Caption: \"{gt_caption[:120]}\"",
                "  Image → Text (top-3 from val set):",
            ] + i2t_lines + [
                f"  Text → Image: GT rank = {gt_rank_t2i} / {all_img_emb.shape[0]}",
                "",
            ]

        report_path = save_dir / "report.txt"
        report_path.write_text("\n".join(report_lines), encoding="utf-8")
        _console.print(
            f"[dim]📷 val samples saved → [cyan]{save_dir}[/cyan]  "
            f"([green]{K} images[/green] + report.txt)[/dim]"
        )

