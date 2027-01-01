"""Hybrid audio denoising data pipeline.

Supports three modes:
1. Synthetic generation (`--mode synthetic`): creates rich clean signals
   (multi-harmonic tones, frequency chirps, amplitude-modulated formant bursts)
   mixed with diverse noise types (white, pink, brown, powerline hum, impulse)
   at randomized SNR levels into clean/ and noisy/ folders (with metadata.csv).
2. Paired real WAV folder (`PairedAudioDataset`): reads matching filenames from
   `<data_dir>/clean/*.wav` and `<data_dir>/noisy/*.wav` (with optional random
   cropping, gain augmentation, and automatic resampling).
3. Dynamic clean + noise folder (`DynamicMixDataset`): mixes clean WAV files
   from `<clean_dir>` with real noise WAV files (or synthetic noise fallback)
   from `<noise_dir>` on the fly at random SNRs.
"""

import argparse
import csv
import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from torch.utils.data import Dataset

from utils import ensure_dir, load_audio, save_audio, set_seed

SR = 16000
DURATION_S = 2.0
NUM_SAMPLES = 1000
NOISE_TYPES = ("white", "pink", "brown", "hum", "impulse")
SIGNAL_TYPES = ("harmonic", "chirp", "formant_burst", "mixed_tone")
AUDIO_EXTS = {".wav", ".flac", ".ogg"}


def _list_audio_files(directory: Union[str, os.PathLike]) -> List[Path]:
    d = Path(directory)
    if not d.exists():
        return []
    return sorted(p for p in d.rglob("*") if p.is_file() and p.suffix.lower() in AUDIO_EXTS)


def generate_noise(
    num_samples: int,
    sr: int = SR,
    noise_type: str = "white",
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Generate unit-RMS-ish noise of the specified type."""
    if rng is None:
        rng = np.random.default_rng()

    nt = noise_type.lower()
    if nt == "white":
        noise = rng.standard_normal(num_samples)
    elif nt == "pink":
        white = rng.standard_normal(num_samples)
        freqs = np.fft.rfftfreq(num_samples)
        scale = 1.0 / np.maximum(np.sqrt(freqs), 1e-3)
        scale[0] = 0.0
        noise = np.fft.irfft(np.fft.rfft(white) * scale, n=num_samples)
    elif nt == "brown":
        white = rng.standard_normal(num_samples)
        freqs = np.fft.rfftfreq(num_samples)
        scale = 1.0 / np.maximum(freqs, 1e-3)
        scale[0] = 0.0
        noise = np.fft.irfft(np.fft.rfft(white) * scale, n=num_samples)
    elif nt == "hum":
        t = np.arange(num_samples, dtype=np.float64) / sr
        base_f = float(rng.choice([50.0, 60.0]))
        hum = np.zeros(num_samples, dtype=np.float64)
        for k in range(1, 5):
            phase = float(rng.uniform(0.0, 2.0 * np.pi))
            hum += (1.0 / k) * np.sin(2.0 * np.pi * base_f * k * t + phase)
        noise = hum + 0.15 * rng.standard_normal(num_samples)
    elif nt == "impulse":
        noise = 0.25 * rng.standard_normal(num_samples)
        num_spikes = max(3, int(rng.integers(3, 18)))
        indices = rng.integers(0, num_samples, size=num_spikes)
        noise[indices] += rng.uniform(2.5, 6.0, size=num_spikes) * rng.choice([-1.0, 1.0], size=num_spikes)
    else:
        raise ValueError(f"Unknown noise_type '{noise_type}'. Choose from {NOISE_TYPES}.")

    rms = float(np.sqrt(np.mean(noise ** 2)))
    if rms > 1e-8:
        noise = noise / rms
    return noise.astype(np.float32)


def generate_clean_signal(
    num_samples: int,
    sr: int = SR,
    signal_type: str = "harmonic",
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Generate a diverse synthetic clean audio signal normalized near 0.5 peak."""
    if rng is None:
        rng = np.random.default_rng()

    t = np.arange(num_samples, dtype=np.float64) / sr
    st = signal_type.lower()

    if st == "harmonic":
        f0 = float(rng.uniform(110.0, 650.0))
        num_harmonics = int(rng.integers(2, 7))
        wave = np.zeros(num_samples, dtype=np.float64)
        for h in range(1, num_harmonics + 1):
            if f0 * h >= sr * 0.45:
                break
            amp = (1.0 / (h ** rng.uniform(0.7, 1.4))) * float(rng.uniform(0.6, 1.0))
            phase = float(rng.uniform(0.0, 2.0 * np.pi))
            wave += amp * np.sin(2.0 * np.pi * f0 * h * t + phase)
        # Smooth amplitude envelope
        mod_freq = float(rng.uniform(1.0, 5.0))
        env = 0.65 + 0.35 * np.sin(2.0 * np.pi * mod_freq * t + rng.uniform(0, 2 * np.pi))
        wave *= env

    elif st == "chirp":
        f_start = float(rng.uniform(120.0, 1200.0))
        f_end = float(rng.uniform(250.0, 2800.0))
        duration = num_samples / float(sr)
        k = (f_end - f_start) / max(duration, 1e-6)
        phase = 2.0 * np.pi * (f_start * t + 0.5 * k * t ** 2) + rng.uniform(0, 2 * np.pi)
        wave = np.sin(phase) + 0.35 * np.sin(2.0 * phase)
        # Soft fade in/out
        fade = min(int(0.04 * sr), num_samples // 10)
        if fade > 0:
            win = np.ones(num_samples, dtype=np.float64)
            win[:fade] = np.linspace(0.0, 1.0, fade)
            win[-fade:] = np.linspace(1.0, 0.0, fade)
            wave *= win

    elif st == "formant_burst":
        # Speech-like modulated bursts with 3 resonant frequencies
        f0 = float(rng.uniform(90.0, 280.0))
        wave = np.zeros(num_samples, dtype=np.float64)
        num_bursts = int(rng.integers(2, 6))
        for _ in range(num_bursts):
            b_len = int(rng.uniform(0.12, 0.45) * sr)
            if b_len >= num_samples:
                b_len = num_samples // 2
            start = int(rng.integers(0, max(1, num_samples - b_len)))
            tb = np.arange(b_len, dtype=np.float64) / sr
            env = np.hanning(b_len)
            formants = [
                rng.uniform(300.0, 800.0),
                rng.uniform(900.0, 2200.0),
                rng.uniform(2300.0, 3400.0),
            ]
            seg = np.zeros(b_len, dtype=np.float64)
            for idx, fm in enumerate(formants):
                gain = 1.0 / (idx + 1)
                seg += gain * np.sin(2.0 * np.pi * fm * tb) * (0.5 + 0.5 * np.sin(2.0 * np.pi * f0 * tb))
            wave[start : start + b_len] += env * seg

    elif st == "mixed_tone":
        num_tones = int(rng.integers(2, 5))
        wave = np.zeros(num_samples, dtype=np.float64)
        for _ in range(num_tones):
            freq = float(rng.uniform(150.0, 1800.0))
            phase = float(rng.uniform(0.0, 2.0 * np.pi))
            amp = float(rng.uniform(0.3, 1.0))
            wave += amp * np.sin(2.0 * np.pi * freq * t + phase)
    else:
        raise ValueError(f"Unknown signal_type '{signal_type}'. Choose from {SIGNAL_TYPES}.")

    peak = float(np.max(np.abs(wave)))
    target_peak = float(rng.uniform(0.35, 0.8))
    if peak > 1e-8:
        wave = wave / peak * target_peak
    return wave.astype(np.float32)


def mix_at_snr(clean: np.ndarray, noise: np.ndarray, snr_db: float) -> Tuple[np.ndarray, np.ndarray]:
    """Mix clean and noise waveforms at the requested SNR (dB), avoiding clipping."""
    clean = np.asarray(clean, dtype=np.float32)
    noise = np.asarray(noise, dtype=np.float32)
    if len(noise) < len(clean):
        reps = int(np.ceil(len(clean) / max(1, len(noise))))
        noise = np.tile(noise, reps)
    noise = noise[: len(clean)]

    clean_rms = float(np.sqrt(np.mean(clean ** 2))) + 1e-8
    noise_rms = float(np.sqrt(np.mean(noise ** 2))) + 1e-8
    desired_noise_rms = clean_rms / (10.0 ** (snr_db / 20.0))
    scaled_noise = noise * (desired_noise_rms / noise_rms)
    noisy = clean + scaled_noise

    # Shared scaling prevents clipping while preserving exact SNR relationship
    peak = max(float(np.max(np.abs(clean))), float(np.max(np.abs(noisy))))
    if peak > 0.99:
        scale = 0.99 / peak
        clean = clean * scale
        noisy = noisy * scale
    return clean.astype(np.float32), noisy.astype(np.float32)


def create_noisy_sample(
    sr: int = SR,
    duration_s: float = DURATION_S,
    snr_db: Optional[float] = None,
    snr_range: Tuple[float, float] = (-2.0, 15.0),
    noise_type: Optional[str] = None,
    signal_type: Optional[str] = None,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Union[str, float]]]:
    """Generate a single matched (clean, noisy, metadata) synthetic audio pair."""
    if rng is None:
        rng = np.random.default_rng()
    num_samples = int(round(sr * duration_s))
    st = signal_type or str(rng.choice(SIGNAL_TYPES))
    nt = noise_type or str(rng.choice(NOISE_TYPES))
    snr = float(snr_db) if snr_db is not None else float(rng.uniform(snr_range[0], snr_range[1]))

    clean = generate_clean_signal(num_samples, sr=sr, signal_type=st, rng=rng)
    noise = generate_noise(num_samples, sr=sr, noise_type=nt, rng=rng)
    clean, noisy = mix_at_snr(clean, noise, snr_db=snr)
    meta = {"signal_type": st, "noise_type": nt, "snr_db": round(snr, 2), "sr": sr}
    return clean, noisy, meta


def generate_dataset(
    output_dir: Union[str, os.PathLike] = "denoiser_dataset",
    num_samples: int = NUM_SAMPLES,
    sr: int = SR,
    duration_s: float = DURATION_S,
    snr_range: Tuple[float, float] = (-2.0, 15.0),
    seed: int = 42,
) -> Path:
    """Generate a diverse synthetic dataset with clean/, noisy/, and metadata.csv."""
    rng = np.random.default_rng(seed)
    out = ensure_dir(output_dir)
    clean_dir = ensure_dir(out / "clean")
    noisy_dir = ensure_dir(out / "noisy")
    meta_path = out / "metadata.csv"

    with meta_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["filename", "signal_type", "noise_type", "snr_db", "sr"])
        writer.writeheader()
        for i in range(num_samples):
            fname = f"{i:05d}.wav"
            clean, noisy, meta = create_noisy_sample(
                sr=sr,
                duration_s=duration_s,
                snr_range=snr_range,
                rng=rng,
            )
            save_audio(clean_dir / fname, clean, sr=sr)
            save_audio(noisy_dir / fname, noisy, sr=sr)
            writer.writerow({"filename": fname, **meta})

    print(f"Generated {num_samples} synthetic pairs in '{out}' (SNR {snr_range[0]}..{snr_range[1]} dB).")
    return out


class PairedAudioDataset(Dataset):
    """Dataset reading paired clean/ and noisy/ WAV files with optional augmentation."""

    def __init__(
        self,
        data_dir: Union[str, os.PathLike],
        file_list: Optional[Sequence[str]] = None,
        sr: int = SR,
        segment_samples: Optional[int] = None,
        augment: bool = False,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.clean_dir = self.data_dir / "clean"
        self.noisy_dir = self.data_dir / "noisy"
        self.sr = sr
        self.segment_samples = segment_samples
        self.augment = augment

        if not self.clean_dir.exists() or not self.noisy_dir.exists():
            raise FileNotFoundError(
                f"Expected 'clean/' and 'noisy/' subdirectories inside '{self.data_dir}'."
            )

        if file_list is None:
            clean_files = {p.name for p in self.clean_dir.iterdir() if p.suffix.lower() in AUDIO_EXTS}
            noisy_files = {p.name for p in self.noisy_dir.iterdir() if p.suffix.lower() in AUDIO_EXTS}
            self.file_list = sorted(clean_files & noisy_files)
        else:
            self.file_list = list(file_list)

        if not self.file_list:
            raise ValueError(f"No matching paired audio files found in '{self.data_dir}'.")

    def __len__(self) -> int:
        return len(self.file_list)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        name = self.file_list[idx]
        clean, _ = load_audio(self.clean_dir / name, target_sr=self.sr, mono=True)
        noisy, _ = load_audio(self.noisy_dir / name, target_sr=self.sr, mono=True)

        min_len = min(len(clean), len(noisy))
        clean = clean[:min_len]
        noisy = noisy[:min_len]

        if self.segment_samples is not None:
            seg = self.segment_samples
            if len(clean) >= seg:
                start = np.random.randint(0, len(clean) - seg + 1) if self.augment else 0
                clean = clean[start : start + seg]
                noisy = noisy[start : start + seg]
            else:
                pad = seg - len(clean)
                clean = np.pad(clean, (0, pad))
                noisy = np.pad(noisy, (0, pad))

        if self.augment:
            gain = float(np.random.uniform(0.6, 1.15))
            peak = max(float(np.max(np.abs(clean))), float(np.max(np.abs(noisy))), 1e-8)
            gain = min(gain, 0.99 / peak)
            clean = clean * gain
            noisy = noisy * gain
            if np.random.rand() < 0.5:
                clean = -clean
                noisy = -noisy

        return (
            torch.from_numpy(np.ascontiguousarray(clean)).unsqueeze(0).float(),
            torch.from_numpy(np.ascontiguousarray(noisy)).unsqueeze(0).float(),
        )


class DynamicMixDataset(Dataset):
    """Dataset dynamically mixing real clean audio with real or synthetic noise."""

    def __init__(
        self,
        clean_dir: Union[str, os.PathLike],
        noise_dir: Optional[Union[str, os.PathLike]] = None,
        clean_files: Optional[Sequence[Path]] = None,
        sr: int = SR,
        segment_samples: int = int(SR * DURATION_S),
        snr_range: Tuple[float, float] = (-2.0, 15.0),
        augment: bool = True,
        seed: Optional[int] = None,
    ) -> None:
        self.sr = sr
        self.segment_samples = segment_samples
        self.snr_range = snr_range
        self.augment = augment
        self.clean_files = list(clean_files) if clean_files is not None else _list_audio_files(clean_dir)
        self.noise_files = _list_audio_files(noise_dir) if noise_dir else []
        self._seed = seed

        if not self.clean_files:
            raise ValueError(f"No clean audio files found in '{clean_dir}'.")

    def __len__(self) -> int:
        return len(self.clean_files)

    def _fit_length(self, audio: np.ndarray, rng: np.random.Generator, loop: bool = False) -> np.ndarray:
        seg = self.segment_samples
        if len(audio) == seg:
            return audio
        if len(audio) > seg:
            start = int(rng.integers(0, len(audio) - seg + 1)) if self.augment else 0
            return audio[start : start + seg]
        if loop and len(audio) > 0:
            reps = int(np.ceil(seg / len(audio)))
            return np.tile(audio, reps)[:seg]
        return np.pad(audio, (0, seg - len(audio)))

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        rng = (
            np.random.default_rng(self._seed + idx)
            if (not self.augment and self._seed is not None)
            else np.random.default_rng()
        )
        clean, _ = load_audio(self.clean_files[idx], target_sr=self.sr, mono=True)
        clean = self._fit_length(clean, rng, loop=False)

        if self.noise_files and rng.random() < 0.8:
            noise_path = self.noise_files[int(rng.integers(0, len(self.noise_files)))]
            noise, _ = load_audio(noise_path, target_sr=self.sr, mono=True)
            noise = self._fit_length(noise, rng, loop=True)
        else:
            nt = str(rng.choice(NOISE_TYPES))
            noise = generate_noise(self.segment_samples, sr=self.sr, noise_type=nt, rng=rng)

        snr_db = float(rng.uniform(self.snr_range[0], self.snr_range[1]))
        clean, noisy = mix_at_snr(clean, noise, snr_db=snr_db)

        if self.augment and rng.random() < 0.5:
            clean = -clean
            noisy = -noisy

        return (
            torch.from_numpy(np.ascontiguousarray(clean)).unsqueeze(0).float(),
            torch.from_numpy(np.ascontiguousarray(noisy)).unsqueeze(0).float(),
        )


def build_datasets(
    data_dir: Union[str, os.PathLike],
    noise_dir: Optional[Union[str, os.PathLike]] = None,
    sr: int = SR,
    segment_samples: Optional[int] = None,
    val_split: float = 0.1,
    snr_range: Tuple[float, float] = (-2.0, 15.0),
    seed: int = 42,
) -> Tuple[Dataset, Dataset]:
    """Auto-detect paired vs dynamic clean+noise folder mode and split train/val."""
    root = Path(data_dir)
    rng = np.random.default_rng(seed)

    if (root / "clean").exists() and (root / "noisy").exists():
        clean_files = {p.name for p in (root / "clean").iterdir() if p.suffix.lower() in AUDIO_EXTS}
        noisy_files = {p.name for p in (root / "noisy").iterdir() if p.suffix.lower() in AUDIO_EXTS}
        all_files = sorted(clean_files & noisy_files)
        if not all_files:
            raise ValueError(f"No paired files found under '{root}/clean' and '{root}/noisy'.")
        perm = rng.permutation(len(all_files))
        n_val = max(1, int(round(len(all_files) * val_split))) if (val_split > 0 and len(all_files) > 1) else 0
        val_files = [all_files[i] for i in perm[:n_val]]
        train_files = [all_files[i] for i in perm[n_val:]] or val_files
        if not val_files:
            val_files = list(train_files)

        train_ds = PairedAudioDataset(
            root, file_list=train_files, sr=sr, segment_samples=segment_samples, augment=True
        )
        val_ds = PairedAudioDataset(
            root, file_list=val_files, sr=sr, segment_samples=segment_samples, augment=False
        )
        return train_ds, val_ds

    # Dynamic mixing mode: `data_dir` holds clean audio files (optionally with `noise_dir`)
    all_clean = _list_audio_files(root)
    if not all_clean:
        raise FileNotFoundError(
            f"No audio files found in '{root}'. Provide either a folder with clean/ & noisy/ "
            "subfolders or a folder of clean WAV files (optionally paired with --noise-dir)."
        )
    seg = segment_samples or int(SR * DURATION_S)
    perm = rng.permutation(len(all_clean))
    n_val = max(1, int(round(len(all_clean) * val_split))) if (val_split > 0 and len(all_clean) > 1) else 0
    val_clean = [all_clean[i] for i in perm[:n_val]]
    train_clean = [all_clean[i] for i in perm[n_val:]] or val_clean
    if not val_clean:
        val_clean = list(train_clean)

    train_ds = DynamicMixDataset(
        root,
        noise_dir=noise_dir,
        clean_files=train_clean,
        sr=sr,
        segment_samples=seg,
        snr_range=snr_range,
        augment=True,
    )
    val_ds = DynamicMixDataset(
        root,
        noise_dir=noise_dir,
        clean_files=val_clean,
        sr=sr,
        segment_samples=seg,
        snr_range=snr_range,
        augment=False,
        seed=seed,
    )
    return train_ds, val_ds


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare synthetic or validate real audio datasets.")
    parser.add_argument("--mode", choices=["synthetic", "inspect"], default="synthetic")
    parser.add_argument("--output-dir", default="denoiser_dataset")
    parser.add_argument("--noise-dir", default=None, help="Optional noise WAV dir for --mode inspect.")
    parser.add_argument("--num-samples", type=int, default=NUM_SAMPLES)
    parser.add_argument("--sr", type=int, default=SR)
    parser.add_argument("--duration", type=float, default=DURATION_S)
    parser.add_argument("--snr-min", type=float, default=-2.0)
    parser.add_argument("--snr-max", type=float, default=15.0)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    if args.mode == "synthetic":
        generate_dataset(
            output_dir=args.output_dir,
            num_samples=args.num_samples,
            sr=args.sr,
            duration_s=args.duration,
            snr_range=(args.snr_min, args.snr_max),
            seed=args.seed,
        )
    else:
        train_ds, val_ds = build_datasets(
            data_dir=args.output_dir,
            noise_dir=args.noise_dir,
            sr=args.sr,
            seed=args.seed,
        )
        print(f"Dataset OK: {len(train_ds)} train samples, {len(val_ds)} val samples.")


if __name__ == "__main__":
    main()
