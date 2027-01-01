"""Objective audio quality and denoising evaluation metrics."""

from typing import Dict, Optional

import numpy as np


def _align_signals(clean: np.ndarray, estimate: np.ndarray):
    clean = np.asarray(clean, dtype=np.float64).squeeze()
    estimate = np.asarray(estimate, dtype=np.float64).squeeze()
    n = min(clean.shape[-1], estimate.shape[-1])
    return clean[:n], estimate[:n]


def compute_snr(clean: np.ndarray, estimate: np.ndarray, eps: float = 1e-10) -> float:
    """Compute Signal-to-Noise Ratio (SNR) in dB."""
    clean, estimate = _align_signals(clean, estimate)
    noise = clean - estimate
    signal_power = float(np.sum(clean ** 2))
    noise_power = float(np.sum(noise ** 2))
    return float(10.0 * np.log10((signal_power + eps) / (noise_power + eps)))


def compute_si_sdr(clean: np.ndarray, estimate: np.ndarray, eps: float = 1e-10) -> float:
    """Compute Scale-Invariant Signal-to-Distortion Ratio (SI-SDR) in dB."""
    clean, estimate = _align_signals(clean, estimate)
    clean = clean - np.mean(clean)
    estimate = estimate - np.mean(estimate)

    target_energy = float(np.sum(clean ** 2)) + eps
    alpha = float(np.dot(estimate, clean)) / target_energy
    s_target = alpha * clean
    e_noise = estimate - s_target

    num = float(np.sum(s_target ** 2)) + eps
    den = float(np.sum(e_noise ** 2)) + eps
    return float(10.0 * np.log10(num / den))


def compute_segmental_snr(
    clean: np.ndarray,
    estimate: np.ndarray,
    frame_len: int = 512,
    hop_len: int = 256,
    min_db: float = -10.0,
    max_db: float = 35.0,
    eps: float = 1e-10,
) -> float:
    """Compute frame-averaged Segmental SNR (dB), clipped to [min_db, max_db]."""
    clean, estimate = _align_signals(clean, estimate)
    if len(clean) < frame_len:
        return float(np.clip(compute_snr(clean, estimate, eps=eps), min_db, max_db))

    scores = []
    for start in range(0, len(clean) - frame_len + 1, hop_len):
        c_frame = clean[start : start + frame_len]
        e_frame = estimate[start : start + frame_len]
        sig_p = float(np.sum(c_frame ** 2))
        if sig_p < 1e-7:
            continue
        noise_p = float(np.sum((c_frame - e_frame) ** 2))
        frame_snr = 10.0 * np.log10((sig_p + eps) / (noise_p + eps))
        scores.append(np.clip(frame_snr, min_db, max_db))

    if not scores:
        return float(np.clip(compute_snr(clean, estimate, eps=eps), min_db, max_db))
    return float(np.mean(scores))


def compute_rmse(clean: np.ndarray, estimate: np.ndarray) -> float:
    """Compute Root Mean Squared Error between clean and estimated waveforms."""
    clean, estimate = _align_signals(clean, estimate)
    return float(np.sqrt(np.mean((clean - estimate) ** 2)))


def compute_stoi_optional(clean: np.ndarray, estimate: np.ndarray, sr: int = 16000) -> Optional[float]:
    """Compute STOI if optional dependency `pystoi` is installed, else return None."""
    try:
        from pystoi import stoi

        clean, estimate = _align_signals(clean, estimate)
        return float(stoi(clean, estimate, sr, extended=False))
    except Exception:
        return None


def compute_pesq_optional(clean: np.ndarray, estimate: np.ndarray, sr: int = 16000) -> Optional[float]:
    """Compute PESQ if optional dependency `pesq` is installed, else return None."""
    try:
        from pesq import pesq

        clean, estimate = _align_signals(clean, estimate)
        mode = "wb" if sr >= 16000 else "nb"
        return float(pesq(sr, clean, estimate, mode))
    except Exception:
        return None


def compute_all_metrics(
    clean: np.ndarray,
    estimate: np.ndarray,
    sr: int = 16000,
    noisy: Optional[np.ndarray] = None,
    include_optional: bool = True,
) -> Dict[str, float]:
    """Compute a dictionary of objective denoising metrics."""
    results: Dict[str, float] = {
        "snr_db": compute_snr(clean, estimate),
        "si_sdr_db": compute_si_sdr(clean, estimate),
        "seg_snr_db": compute_segmental_snr(clean, estimate),
        "rmse": compute_rmse(clean, estimate),
    }
    if noisy is not None:
        noisy_snr = compute_snr(clean, noisy)
        noisy_sisdr = compute_si_sdr(clean, noisy)
        results["input_snr_db"] = noisy_snr
        results["input_si_sdr_db"] = noisy_sisdr
        results["snr_improvement_db"] = results["snr_db"] - noisy_snr
        results["si_sdr_improvement_db"] = results["si_sdr_db"] - noisy_sisdr

    if include_optional:
        stoi_score = compute_stoi_optional(clean, estimate, sr)
        if stoi_score is not None:
            results["stoi"] = stoi_score
        pesq_score = compute_pesq_optional(clean, estimate, sr)
        if pesq_score is not None:
            results["pesq"] = pesq_score

    return results
