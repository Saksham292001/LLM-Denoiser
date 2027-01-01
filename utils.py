"""Utility helpers for device management, reproducibility, config, and audio I/O."""

import json
import os
import random
from pathlib import Path
from typing import Any, Dict, Tuple, Union

import numpy as np
import soundfile as sf
import torch


def get_device(prefer: str = "auto") -> torch.device:
    """Return the best available torch.device ('cuda', 'mps', or 'cpu')."""
    if prefer and prefer != "auto":
        return torch.device(prefer)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int = 42) -> None:
    """Set random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ensure_dir(path: Union[str, os.PathLike]) -> Path:
    """Create a directory (and parents) if it does not exist, returning a Path."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_json(data: Dict[str, Any], path: Union[str, os.PathLike]) -> None:
    """Save a dictionary as formatted JSON."""
    p = Path(path)
    ensure_dir(p.parent)
    with p.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, sort_keys=True)


def load_json(path: Union[str, os.PathLike]) -> Dict[str, Any]:
    """Load a JSON file into a dictionary."""
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def resample_audio(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Resample a 1D float32 numpy waveform from orig_sr to target_sr."""
    if orig_sr == target_sr or len(audio) == 0:
        return audio.astype(np.float32, copy=False)
    try:
        from math import gcd
        from scipy.signal import resample_poly

        divisor = gcd(orig_sr, target_sr)
        up = target_sr // divisor
        down = orig_sr // divisor
        return resample_poly(audio, up, down).astype(np.float32)
    except ImportError:
        try:
            import torchaudio.functional as AF

            t = torch.from_numpy(audio).float().unsqueeze(0)
            return AF.resample(t, orig_sr, target_sr).squeeze(0).numpy().astype(np.float32)
        except Exception:
            # Pure NumPy linear interpolation fallback
            duration = len(audio) / float(orig_sr)
            new_len = max(1, int(round(duration * target_sr)))
            x_old = np.linspace(0.0, 1.0, len(audio), endpoint=False)
            x_new = np.linspace(0.0, 1.0, new_len, endpoint=False)
            return np.interp(x_new, x_old, audio).astype(np.float32)


def load_audio(
    path: Union[str, os.PathLike],
    target_sr: int = 16000,
    mono: bool = True,
) -> Tuple[np.ndarray, int]:
    """Load an audio file, optionally convert to mono, and resample to target_sr.

    Returns:
        Tuple of (waveform as float32 1D np.ndarray if mono else (samples, channels), sample_rate).
    """
    audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if mono and audio.ndim == 2:
        audio = audio.mean(axis=1)
    if target_sr is not None and sr != target_sr:
        if audio.ndim == 1:
            audio = resample_audio(audio, sr, target_sr)
        else:
            channels = [resample_audio(audio[:, c], sr, target_sr) for c in range(audio.shape[1])]
            audio = np.stack(channels, axis=1)
        sr = target_sr
    return audio.astype(np.float32, copy=False), sr


def save_audio(
    path: Union[str, os.PathLike],
    audio: Union[np.ndarray, torch.Tensor],
    sr: int = 16000,
    peak_normalize: bool = False,
) -> Path:
    """Save a 1D waveform (numpy array or torch tensor) to disk as WAV."""
    if isinstance(audio, torch.Tensor):
        audio = audio.detach().cpu().numpy()
    audio = np.asarray(audio, dtype=np.float32).squeeze()
    if peak_normalize:
        peak = float(np.max(np.abs(audio))) if audio.size else 0.0
        if peak > 1e-8:
            audio = audio / peak * 0.99
    audio = np.clip(audio, -1.0, 1.0)
    out_path = Path(path)
    ensure_dir(out_path.parent)
    sf.write(str(out_path), audio, sr)
    return out_path
