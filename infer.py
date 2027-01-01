"""CLI inference script with overlap-add chunking for arbitrary-length audio."""

import argparse
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import numpy as np
import torch

from data import AUDIO_EXTS, SR, create_noisy_sample
from metrics import compute_all_metrics
from model import build_model, get_default_model_config
from utils import ensure_dir, get_device, load_audio, save_audio


def load_model_from_checkpoint(
    checkpoint_path: Union[str, Path],
    device: Optional[torch.device] = None,
    fallback_model: str = "demucs_unet",
) -> Tuple[torch.nn.Module, int, Dict]:
    """Load a denoiser model and sample rate from a checkpoint file.

    Supports both self-contained dict checkpoints saved by `train.py` and
    legacy raw `state_dict` checkpoints.
    """
    if device is None:
        device = get_device()
    ckpt = torch.load(str(checkpoint_path), map_location=device, weights_only=False)

    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        model_name = ckpt.get("model_name", fallback_model)
        model_config = ckpt.get("model_config") or get_default_model_config(model_name)
        sr = int(ckpt.get("sr", SR))
        model = build_model(model_name, **model_config).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        meta = {
            "model_name": model_name,
            "model_config": model_config,
            "epoch": ckpt.get("epoch"),
            "best_val_loss": ckpt.get("best_val_loss"),
            "sr": sr,
        }
    else:
        # Legacy state_dict compatibility (original DeeperDenoiser)
        model_name = "deeper_cnn"
        model_config = get_default_model_config(model_name)
        sr = SR
        model = build_model(model_name, **model_config).to(device)
        model.load_state_dict(ckpt)
        meta = {"model_name": model_name, "model_config": model_config, "sr": sr}

    model.eval()
    return model, sr, meta


@torch.no_grad()
def denoise_waveform(
    model: torch.nn.Module,
    noisy_audio: np.ndarray,
    device: torch.device,
    sr: int = SR,
    chunk_s: float = 4.0,
    overlap_s: float = 0.5,
) -> np.ndarray:
    """Denoise a 1D float32 numpy waveform of any length using overlap-add."""
    audio = np.asarray(noisy_audio, dtype=np.float32).squeeze()
    total_len = audio.shape[0]
    if total_len == 0:
        return audio

    chunk_len = max(1, int(round(chunk_s * sr)))
    overlap_len = max(0, min(int(round(overlap_s * sr)), chunk_len // 2))

    # Short audio: run directly in a single pass
    if total_len <= chunk_len or chunk_len <= 0:
        tensor = torch.from_numpy(np.ascontiguousarray(audio)).unsqueeze(0).unsqueeze(0).float().to(device)
        out = model(tensor).squeeze().cpu().numpy().astype(np.float32)
        return out[:total_len]

    hop_len = max(1, chunk_len - overlap_len)
    if overlap_len > 0:
        window = np.ones(chunk_len, dtype=np.float32)
        fade = np.linspace(0.0, 1.0, overlap_len, dtype=np.float32)
        window[:overlap_len] = fade
        window[-overlap_len:] = fade[::-1]
    else:
        window = np.ones(chunk_len, dtype=np.float32)

    out_acc = np.zeros(total_len, dtype=np.float32)
    win_acc = np.zeros(total_len, dtype=np.float32)

    starts = list(range(0, max(1, total_len - chunk_len + 1), hop_len))
    if starts[-1] + chunk_len < total_len:
        starts.append(total_len - chunk_len)

    for start in starts:
        end = start + chunk_len
        chunk = audio[start:end]
        tensor = torch.from_numpy(np.ascontiguousarray(chunk)).unsqueeze(0).unsqueeze(0).float().to(device)
        pred = model(tensor).squeeze().cpu().numpy().astype(np.float32)
        if pred.shape[0] != chunk_len:
            pred = pred[:chunk_len]
        out_acc[start:end] += pred * window
        win_acc[start:end] += window

    mask = win_acc > 1e-8
    out_acc[mask] /= win_acc[mask]
    return out_acc


def denoise_file(
    input_path: Union[str, Path],
    output_path: Union[str, Path],
    checkpoint_path: Union[str, Path],
    clean_path: Optional[Union[str, Path]] = None,
    chunk_s: float = 4.0,
    overlap_s: float = 0.5,
    peak_normalize: bool = False,
    device_pref: str = "auto",
) -> Tuple[np.ndarray, Optional[Dict[str, float]]]:
    """Denoise a single audio file and optionally compute metrics vs clean_path."""
    device = get_device(device_pref)
    model, sr, _ = load_model_from_checkpoint(checkpoint_path, device=device)

    noisy, _ = load_audio(input_path, target_sr=sr, mono=True)
    denoised = denoise_waveform(model, noisy, device=device, sr=sr, chunk_s=chunk_s, overlap_s=overlap_s)
    save_audio(output_path, denoised, sr=sr, peak_normalize=peak_normalize)
    print(f"Saved denoised audio to '{output_path}' ({len(denoised) / sr:.2f}s @ {sr} Hz).")

    metrics = None
    if clean_path is not None:
        clean, _ = load_audio(clean_path, target_sr=sr, mono=True)
        metrics = compute_all_metrics(clean, denoised, sr=sr, noisy=noisy)
        print(
            f"Metrics | SNR: {metrics['input_snr_db']:.2f} -> {metrics['snr_db']:.2f} dB "
            f"({metrics['snr_improvement_db']:+.2f} dB) | "
            f"SI-SDR: {metrics['input_si_sdr_db']:.2f} -> {metrics['si_sdr_db']:.2f} dB "
            f"({metrics['si_sdr_improvement_db']:+.2f} dB)"
        )
    return denoised, metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run audio denoising inference.")
    parser.add_argument("--input", default=None, help="Input WAV file or directory.")
    parser.add_argument("--output", default="denoised_output.wav", help="Output file or directory.")
    parser.add_argument("--checkpoint", default="denoiser_checkpoints/best.pt")
    parser.add_argument("--clean", default=None, help="Optional clean reference WAV for metric evaluation.")
    parser.add_argument("--chunk-s", type=float, default=4.0)
    parser.add_argument("--overlap-s", type=float, default=0.5)
    parser.add_argument("--peak-normalize", action="store_true")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--demo", action="store_true", help="Generate a matched synthetic test sample first.")
    parser.add_argument("--demo-snr", type=float, default=3.0)
    parser.add_argument("--demo-noise", default="white")
    parser.add_argument("--demo-signal", default="harmonic")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = get_device(args.device)

    input_path = args.input
    clean_path = args.clean

    if args.demo or input_path is None:
        clean_wave, noisy_wave, meta = create_noisy_sample(
            sr=SR,
            duration_s=2.0,
            snr_db=args.demo_snr,
            noise_type=args.demo_noise,
            signal_type=args.demo_signal,
        )
        clean_path = "test_clean_sample.wav"
        input_path = "test_noisy_sample.wav"
        save_audio(clean_path, clean_wave, sr=SR)
        save_audio(input_path, noisy_wave, sr=SR)
        print(f"Generated matched demo pair: {clean_path}, {input_path} ({meta})")

    in_p = Path(input_path)
    out_p = Path(args.output)

    if in_p.is_dir():
        ensure_dir(out_p)
        model, sr, _ = load_model_from_checkpoint(args.checkpoint, device=device)
        files = sorted(p for p in in_p.iterdir() if p.is_file() and p.suffix.lower() in AUDIO_EXTS)
        if not files:
            raise FileNotFoundError(f"No audio files found in '{in_p}'.")
        for f in files:
            noisy, _ = load_audio(f, target_sr=sr, mono=True)
            denoised = denoise_waveform(
                model, noisy, device=device, sr=sr, chunk_s=args.chunk_s, overlap_s=args.overlap_s
            )
            save_audio(out_p / f.name, denoised, sr=sr, peak_normalize=args.peak_normalize)
        print(f"Denoised {len(files)} files from '{in_p}' into '{out_p}'.")
    else:
        denoise_file(
            input_path=in_p,
            output_path=out_p,
            checkpoint_path=args.checkpoint,
            clean_path=clean_path,
            chunk_s=args.chunk_s,
            overlap_s=args.overlap_s,
            peak_normalize=args.peak_normalize,
            device_pref=args.device,
        )


if __name__ == "__main__":
    main()
