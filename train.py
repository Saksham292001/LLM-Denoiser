"""CLI training pipeline for LLM-Denoiser.

Features:
- Selectable architecture: DemucsUNet1D (default) or fixed DeeperDenoiser baseline
- Hybrid data loading (paired clean/noisy folders or dynamic clean+noise mixing)
- Combined L1 + Multi-Resolution STFT + SI-SDR loss
- Train/validation split with SNR & SI-SDR improvement evaluation
- AdamW optimizer, cosine annealing LR schedule with warmup, grad clipping, AMP
- Best + last checkpointing, JSON config saving, CSV metrics log, optional TensorBoard
- Resume support and early stopping
"""

import argparse
import csv
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from data import DURATION_S, SR, build_datasets
from losses import CombinedDenoiseLoss
from metrics import compute_si_sdr, compute_snr
from model import build_model, count_parameters, get_default_model_config
from utils import ensure_dir, get_device, save_json, set_seed


def make_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    total_epochs: int,
    warmup_epochs: int = 1,
    min_lr_ratio: float = 0.05,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Linear warmup followed by cosine decay."""

    def lr_lambda(epoch: int) -> float:
        if warmup_epochs > 0 and epoch < warmup_epochs:
            return float(epoch + 1) / float(max(1, warmup_epochs))
        progress = (epoch - warmup_epochs) / float(max(1, total_epochs - warmup_epochs))
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[torch.optim.lr_scheduler.LRScheduler],
    epoch: int,
    best_val_loss: float,
    model_name: str,
    model_config: Dict[str, Any],
    sr: int,
) -> None:
    """Save a self-contained checkpoint including architecture config for inference."""
    ensure_dir(path.parent)
    payload = {
        "epoch": epoch,
        "best_val_loss": best_val_loss,
        "model_name": model_name,
        "model_config": model_config,
        "sr": sr,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
    }
    torch.save(payload, str(path))


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    dataloader: DataLoader,
    criterion: CombinedDenoiseLoss,
    device: torch.device,
) -> Dict[str, float]:
    """Run validation and return average loss terms plus SNR/SI-SDR metrics."""
    model.eval()
    total_loss = 0.0
    total_l1 = 0.0
    total_mrstft = 0.0
    snr_vals: List[float] = []
    snr_imp_vals: List[float] = []
    sisdr_vals: List[float] = []
    sisdr_imp_vals: List[float] = []
    n_batches = 0

    for clean, noisy in dataloader:
        clean = clean.to(device, non_blocking=True)
        noisy = noisy.to(device, non_blocking=True)
        pred = model(noisy)

        parts = criterion.breakdown(pred, clean)
        total_loss += parts["total"]
        total_l1 += parts["l1"]
        total_mrstft += parts["mrstft"]
        n_batches += 1

        c_np = clean.squeeze(1).cpu().numpy()
        n_np = noisy.squeeze(1).cpu().numpy()
        p_np = pred.squeeze(1).cpu().numpy()
        for c, n, p in zip(c_np, n_np, p_np):
            in_snr = compute_snr(c, n)
            out_snr = compute_snr(c, p)
            in_si = compute_si_sdr(c, n)
            out_si = compute_si_sdr(c, p)
            snr_vals.append(out_snr)
            snr_imp_vals.append(out_snr - in_snr)
            sisdr_vals.append(out_si)
            sisdr_imp_vals.append(out_si - in_si)

    denom = max(1, n_batches)
    return {
        "val_loss": total_loss / denom,
        "val_l1": total_l1 / denom,
        "val_mrstft": total_mrstft / denom,
        "val_snr_db": float(np.mean(snr_vals)) if snr_vals else 0.0,
        "val_snr_imp_db": float(np.mean(snr_imp_vals)) if snr_imp_vals else 0.0,
        "val_si_sdr_db": float(np.mean(sisdr_vals)) if sisdr_vals else 0.0,
        "val_si_sdr_imp_db": float(np.mean(sisdr_imp_vals)) if sisdr_imp_vals else 0.0,
    }


def _try_create_tb_writer(log_dir: Path):
    try:
        from torch.utils.tensorboard import SummaryWriter

        return SummaryWriter(log_dir=str(log_dir))
    except Exception:
        return None


def train_model(args: argparse.Namespace) -> Path:
    set_seed(args.seed)
    device = get_device(args.device)
    use_amp = bool(args.amp and device.type == "cuda")

    segment_samples = int(round(args.sr * args.segment_s)) if args.segment_s else None
    if args.val_dir:
        train_ds, _ = build_datasets(
            data_dir=args.data_dir,
            noise_dir=args.noise_dir,
            sr=args.sr,
            segment_samples=segment_samples,
            val_split=0.0,
            snr_range=(args.snr_min, args.snr_max),
            seed=args.seed,
        )
        _, val_ds = build_datasets(
            data_dir=args.val_dir,
            noise_dir=args.noise_dir,
            sr=args.sr,
            segment_samples=segment_samples,
            val_split=0.0,
            snr_range=(args.snr_min, args.snr_max),
            seed=args.seed,
        )
    else:
        train_ds, val_ds = build_datasets(
            data_dir=args.data_dir,
            noise_dir=args.noise_dir,
            sr=args.sr,
            segment_samples=segment_samples,
            val_split=args.val_split,
            snr_range=(args.snr_min, args.snr_max),
            seed=args.seed,
        )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    model_config = get_default_model_config(args.model)
    if args.model in ("demucs_unet", "demucs", "unet"):
        model_config.update(
            {
                "hidden": args.hidden,
                "depth": args.depth,
                "bottleneck": args.bottleneck,
                "bottleneck_layers": args.bottleneck_layers,
                "residual": args.residual,
            }
        )
    elif args.model in ("stft_mask", "stft", "crn"):
        model_config.update(
            {
                "hidden": args.hidden,
                "depth": args.depth,
                "rnn_hidden": args.rnn_hidden,
                "rnn_layers": args.bottleneck_layers,
            }
        )
    else:
        model_config.update({"hidden": args.hidden})

    model = build_model(args.model, **model_config).to(device)
    criterion = CombinedDenoiseLoss(
        l1_weight=args.l1_weight,
        mrstft_weight=args.mrstft_weight,
        sisdr_weight=args.sisdr_weight,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = make_lr_scheduler(optimizer, total_epochs=args.epochs, warmup_epochs=args.warmup_epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if hasattr(torch, "amp") else None

    save_dir = ensure_dir(args.save_dir)
    save_json(
        {
            "model_name": args.model,
            "model_config": model_config,
            "train_args": vars(args),
            "num_parameters": count_parameters(model),
            "train_samples": len(train_ds),
            "val_samples": len(val_ds),
        },
        save_dir / "config.json",
    )

    start_epoch = 0
    best_val_loss = float("inf")
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if scheduler is not None and ckpt.get("scheduler_state_dict"):
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch = int(ckpt.get("epoch", 0))
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        print(f"Resumed from '{args.resume}' at epoch {start_epoch} (best_val_loss={best_val_loss:.4f}).")

    print(
        f"Device: {device} | Model: {args.model} ({count_parameters(model):,} params) | "
        f"Train: {len(train_ds)} | Val: {len(val_ds)} | AMP: {use_amp}"
    )

    csv_path = save_dir / "metrics.csv"
    fieldnames = [
        "epoch",
        "lr",
        "train_loss",
        "val_loss",
        "val_l1",
        "val_mrstft",
        "val_snr_db",
        "val_snr_imp_db",
        "val_si_sdr_db",
        "val_si_sdr_imp_db",
    ]
    write_header = not csv_path.exists() or start_epoch == 0
    mode = "w" if write_header else "a"

    tb_writer = _try_create_tb_writer(save_dir / "tb") if args.tensorboard else None
    epochs_no_improve = 0
    best_path = save_dir / "best.pt"
    last_path = save_dir / "last.pt"

    with csv_path.open(mode, newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()

        for epoch in range(start_epoch, args.epochs):
            model.train()
            running_loss = 0.0
            n_steps = 0
            pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{args.epochs}", leave=False)

            for clean, noisy in pbar:
                clean = clean.to(device, non_blocking=True)
                noisy = noisy.to(device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
                if use_amp and scaler is not None:
                    with torch.amp.autocast("cuda"):
                        pred = model(noisy)
                        loss = criterion(pred, clean)
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    pred = model(noisy)
                    loss = criterion(pred, clean)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                    optimizer.step()

                loss_val = float(loss.item())
                running_loss += loss_val
                n_steps += 1
                pbar.set_postfix(loss=f"{loss_val:.4f}")

            train_loss = running_loss / max(1, n_steps)
            val_metrics = evaluate(model, val_loader, criterion, device)
            current_lr = float(optimizer.param_groups[0]["lr"])
            scheduler.step()

            row = {
                "epoch": epoch + 1,
                "lr": current_lr,
                "train_loss": train_loss,
                **val_metrics,
            }
            writer.writerow(row)
            csv_file.flush()

            if tb_writer is not None:
                for k, v in row.items():
                    if k != "epoch":
                        tb_writer.add_scalar(k, v, epoch + 1)

            improved = val_metrics["val_loss"] < best_val_loss
            if improved:
                best_val_loss = val_metrics["val_loss"]
                epochs_no_improve = 0
                save_checkpoint(
                    best_path,
                    model,
                    optimizer,
                    scheduler,
                    epoch + 1,
                    best_val_loss,
                    args.model,
                    model_config,
                    args.sr,
                )
            else:
                epochs_no_improve += 1

            save_checkpoint(
                last_path,
                model,
                optimizer,
                scheduler,
                epoch + 1,
                best_val_loss,
                args.model,
                model_config,
                args.sr,
            )

            marker = " *best*" if improved else ""
            print(
                f"Epoch {epoch + 1:03d}/{args.epochs:03d} | lr={current_lr:.2e} | "
                f"train={train_loss:.4f} | val={val_metrics['val_loss']:.4f} | "
                f"SNR={val_metrics['val_snr_db']:.2f}dB ({val_metrics['val_snr_imp_db']:+.2f}) | "
                f"SI-SDR={val_metrics['val_si_sdr_db']:.2f}dB ({val_metrics['val_si_sdr_imp_db']:+.2f}){marker}"
            )

            if args.patience > 0 and epochs_no_improve >= args.patience:
                print(f"Early stopping after {epochs_no_improve} epochs without validation improvement.")
                break

    if tb_writer is not None:
        tb_writer.close()

    print(f"Training complete. Best checkpoint: '{best_path}' | Metrics: '{csv_path}'")
    return best_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train LLM-Denoiser audio denoising model.")
    parser.add_argument("--data-dir", default="denoiser_dataset")
    parser.add_argument("--val-dir", default=None, help="Optional held-out validation dataset directory.")
    parser.add_argument("--noise-dir", default=None, help="Optional real noise WAV dir for dynamic mixing.")
    parser.add_argument("--save-dir", default="denoiser_checkpoints")
    parser.add_argument("--model", choices=["demucs_unet", "stft_mask", "deeper_cnn"], default="demucs_unet")
    parser.add_argument("--hidden", type=int, default=32)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--rnn-hidden", type=int, default=128, help="BiGRU hidden size for stft_mask.")
    parser.add_argument("--bottleneck", choices=["gru", "lstm", "none"], default="gru")
    parser.add_argument("--bottleneck-layers", type=int, default=2)
    parser.add_argument(
        "--residual",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Predict residual correction added to input (use --no-residual to disable).",
    )
    parser.add_argument("--sr", type=int, default=SR)
    parser.add_argument("--segment-s", type=float, default=DURATION_S)
    parser.add_argument("--snr-min", type=float, default=-2.0)
    parser.add_argument("--snr-max", type=float, default=15.0)
    parser.add_argument("--val-split", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--warmup-epochs", type=int, default=1)
    parser.add_argument("--grad-clip", type=float, default=5.0)
    parser.add_argument("--l1-weight", type=float, default=10.0)
    parser.add_argument("--mrstft-weight", type=float, default=0.1)
    parser.add_argument("--sisdr-weight", type=float, default=0.0)
    parser.add_argument("--patience", type=int, default=0, help="Early stopping patience (0 disables).")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--amp", action="store_true", help="Enable CUDA mixed precision.")
    parser.add_argument("--tensorboard", action="store_true", help="Log scalars to TensorBoard if installed.")
    parser.add_argument("--resume", default=None, help="Path to checkpoint to resume training from.")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_model(args)


if __name__ == "__main__":
    main()
