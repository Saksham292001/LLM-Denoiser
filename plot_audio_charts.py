"""Visualization utilities for waveforms, spectrograms, residuals, and training curves."""

import argparse
import csv
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from metrics import compute_all_metrics
from utils import load_audio

SR = 16000


def _compute_log_spec_db(
    audio: np.ndarray,
    sr: int = SR,
    n_fft: int = 1024,
    hop_length: int = 256,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute magnitude spectrogram in dB using scipy or numpy fallback."""
    audio = np.asarray(audio, dtype=np.float32).squeeze()
    n_fft = min(n_fft, max(64, len(audio)))
    hop_length = min(hop_length, max(16, n_fft // 4))
    try:
        from scipy.signal import stft

        freqs, times, zxx = stft(
            audio,
            fs=sr,
            window="hann",
            nperseg=n_fft,
            noverlap=n_fft - hop_length,
            padded=True,
        )
        mag = np.abs(zxx)
    except ImportError:
        window = np.hanning(n_fft).astype(np.float32)
        frames = []
        for start in range(0, max(1, len(audio) - n_fft + 1), hop_length):
            seg = audio[start : start + n_fft]
            if len(seg) < n_fft:
                seg = np.pad(seg, (0, n_fft - len(seg)))
            frames.append(np.abs(np.fft.rfft(seg * window)))
        mag = np.stack(frames, axis=1)
        freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
        times = np.arange(mag.shape[1]) * (hop_length / float(sr))

    ref = max(float(np.max(mag)), 1e-8)
    spec_db = 20.0 * np.log10(np.maximum(mag / ref, 1e-5))
    return freqs, times, spec_db


def create_waveform_figure(
    noisy: np.ndarray,
    denoised: np.ndarray,
    clean: Optional[np.ndarray] = None,
    sr: int = SR,
    metrics: Optional[Dict[str, float]] = None,
) -> plt.Figure:
    """Create a waveform comparison figure (clean optional, noisy, denoised)."""
    panels = []
    if clean is not None:
        panels.append(("Clean Reference", clean, "#2563eb"))
    panels.append(("Noisy Input", noisy, "#dc2626"))
    panels.append(("Denoised Output", denoised, "#16a34a"))

    fig, axes = plt.subplots(len(panels), 1, figsize=(11, 2.6 * len(panels)), sharex=True)
    if len(panels) == 1:
        axes = [axes]

    title = "Audio Waveform Comparison"
    if metrics and "snr_improvement_db" in metrics:
        title += (
            f"  |  SNR: {metrics['input_snr_db']:.1f} -> {metrics['snr_db']:.1f} dB "
            f"({metrics['snr_improvement_db']:+.1f} dB)  |  "
            f"SI-SDR: {metrics['input_si_sdr_db']:.1f} -> {metrics['si_sdr_db']:.1f} dB "
            f"({metrics['si_sdr_improvement_db']:+.1f} dB)"
        )
    fig.suptitle(title, fontsize=12, fontweight="bold")

    for ax, (label, sig, color) in zip(axes, panels):
        t = np.arange(len(sig)) / float(sr)
        ax.plot(t, sig, color=color, linewidth=0.75)
        ax.set_title(label, fontsize=10, loc="left")
        ax.set_ylabel("Amp")
        ax.set_ylim(-1.05, 1.05)
        ax.grid(alpha=0.25)

    axes[-1].set_xlabel("Time (s)")
    fig.tight_layout(rect=[0, 0.0, 1, 0.95])
    return fig


def create_spectrogram_figure(
    noisy: np.ndarray,
    denoised: np.ndarray,
    clean: Optional[np.ndarray] = None,
    sr: int = SR,
    n_fft: int = 1024,
    hop_length: int = 256,
) -> plt.Figure:
    """Create spectrogram comparison figure including removed noise residual."""
    n = min(len(noisy), len(denoised))
    residual = noisy[:n] - denoised[:n]

    panels = []
    if clean is not None:
        panels.append(("Clean Reference Spectrogram", clean))
    panels.append(("Noisy Input Spectrogram", noisy))
    panels.append(("Denoised Output Spectrogram", denoised))
    panels.append(("Removed Noise Residual (Noisy - Denoised)", residual))

    fig, axes = plt.subplots(len(panels), 1, figsize=(11, 2.5 * len(panels)), sharex=True)
    fig.suptitle("Spectrogram Comparison (dB)", fontsize=12, fontweight="bold")

    im = None
    for ax, (label, sig) in zip(axes, panels):
        freqs, times, spec_db = _compute_log_spec_db(sig, sr=sr, n_fft=n_fft, hop_length=hop_length)
        im = ax.pcolormesh(
            times,
            freqs,
            spec_db,
            shading="auto",
            cmap="magma",
            vmin=-80,
            vmax=0,
        )
        ax.set_title(label, fontsize=10, loc="left")
        ax.set_ylabel("Freq (Hz)")
        ax.set_ylim(0, sr / 2)

    axes[-1].set_xlabel("Time (s)")
    fig.tight_layout(rect=[0, 0.0, 0.92, 0.96])
    if im is not None:
        cbar_ax = fig.add_axes([0.935, 0.12, 0.018, 0.78])
        fig.colorbar(im, cax=cbar_ax, label="dB")
    return fig


def create_training_curves_figure(metrics_csv: Union[str, Path]) -> plt.Figure:
    """Plot training/validation loss and SNR/SI-SDR curves from metrics.csv."""
    epochs, train_loss, val_loss, val_snr, val_sisdr, val_snr_imp, val_sisdr_imp = (
        [], [], [], [], [], [], []
    )
    with Path(metrics_csv).open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            epochs.append(int(row["epoch"]))
            train_loss.append(float(row["train_loss"]))
            val_loss.append(float(row["val_loss"]))
            val_snr.append(float(row["val_snr_db"]))
            val_sisdr.append(float(row["val_si_sdr_db"]))
            val_snr_imp.append(float(row["val_snr_imp_db"]))
            val_sisdr_imp.append(float(row["val_si_sdr_imp_db"]))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    fig.suptitle("Training Progress", fontsize=13, fontweight="bold")

    axes[0].plot(epochs, train_loss, label="Train Loss", marker="o", markersize=3)
    axes[0].plot(epochs, val_loss, label="Val Loss", marker="s", markersize=3)
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    axes[1].plot(epochs, val_snr, label="Val SNR (dB)", marker="o", markersize=3)
    axes[1].plot(epochs, val_sisdr, label="Val SI-SDR (dB)", marker="s", markersize=3)
    axes[1].set_title("Output Quality (dB)")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    axes[1].grid(alpha=0.25)

    axes[2].plot(epochs, val_snr_imp, label="ΔSNR (dB)", marker="o", markersize=3)
    axes[2].plot(epochs, val_sisdr_imp, label="ΔSI-SDR (dB)", marker="s", markersize=3)
    axes[2].axhline(0.0, color="gray", linestyle="--", linewidth=0.8)
    axes[2].set_title("Improvement Over Noisy (dB)")
    axes[2].set_xlabel("Epoch")
    axes[2].legend()
    axes[2].grid(alpha=0.25)

    fig.tight_layout(rect=[0, 0.0, 1, 0.93])
    return fig


def plot_audio_comparison(
    noisy_path: Union[str, Path],
    denoised_path: Union[str, Path],
    clean_path: Optional[Union[str, Path]] = None,
    output_dir: Union[str, Path] = ".",
    sr: int = SR,
) -> None:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    noisy, _ = load_audio(noisy_path, target_sr=sr, mono=True)
    denoised, _ = load_audio(denoised_path, target_sr=sr, mono=True)
    clean = load_audio(clean_path, target_sr=sr, mono=True)[0] if clean_path and Path(clean_path).exists() else None
    metrics = compute_all_metrics(clean, denoised, sr=sr, noisy=noisy) if clean is not None else None

    wf_fig = create_waveform_figure(noisy, denoised, clean=clean, sr=sr, metrics=metrics)
    wf_path = out_dir / "audio_waveforms.png"
    wf_fig.savefig(wf_path, dpi=150)
    plt.close(wf_fig)
    print(f"Waveform chart saved to '{wf_path}'.")

    sp_fig = create_spectrogram_figure(noisy, denoised, clean=clean, sr=sr)
    sp_path = out_dir / "spectrogram_comparison.png"
    sp_fig.savefig(sp_path, dpi=150)
    plt.close(sp_fig)
    print(f"Spectrogram chart saved to '{sp_path}'.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot audio denoising comparisons and training curves.")
    parser.add_argument("--clean", default="test_clean_sample.wav", help="Matched clean reference WAV.")
    parser.add_argument("--noisy", default="test_noisy_sample.wav", help="Noisy input WAV.")
    parser.add_argument("--denoised", default="denoised_output.wav", help="Denoised output WAV.")
    parser.add_argument("--metrics-csv", default=None, help="Optional metrics.csv to plot training curves.")
    parser.add_argument("--output-dir", default=".")
    parser.add_argument("--sr", type=int, default=SR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if Path(args.noisy).exists() and Path(args.denoised).exists():
        plot_audio_comparison(
            noisy_path=args.noisy,
            denoised_path=args.denoised,
            clean_path=args.clean if args.clean and Path(args.clean).exists() else None,
            output_dir=args.output_dir,
            sr=args.sr,
        )
    else:
        print(f"Skipping audio plots ('{args.noisy}' or '{args.denoised}' not found).")

    if args.metrics_csv and Path(args.metrics_csv).exists():
        fig = create_training_curves_figure(args.metrics_csv)
        out_path = Path(args.output_dir) / "training_curves.png"
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        print(f"Training curves saved to '{out_path}'.")


if __name__ == "__main__":
    main()
