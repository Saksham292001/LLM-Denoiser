"""Unit and integration smoke tests for LLM-Denoiser."""

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data import (
    NOISE_TYPES,
    SIGNAL_TYPES,
    DynamicMixDataset,
    PairedAudioDataset,
    build_datasets,
    create_noisy_sample,
    generate_dataset,
    mix_at_snr,
)
from infer import denoise_waveform, load_model_from_checkpoint
from losses import CombinedDenoiseLoss, MultiResolutionSTFTLoss, SISDRLoss
from metrics import compute_all_metrics, compute_si_sdr, compute_snr
from model import DeeperDenoiser, DemucsUNet1D, build_model, count_parameters
from plot_audio_charts import (
    create_spectrogram_figure,
    create_training_curves_figure,
    create_waveform_figure,
)
from train import save_checkpoint
from utils import save_audio


@pytest.mark.parametrize("length", [127, 256, 1001, 4096, 8003, 16000])
@pytest.mark.parametrize("bottleneck", ["gru", "lstm", "none"])
def test_demucs_unet_exact_length(length, bottleneck):
    model = DemucsUNet1D(hidden=8, depth=3, bottleneck=bottleneck, bottleneck_layers=1)
    x = torch.randn(2, 1, length)
    y = model(x)
    assert y.shape == x.shape
    assert torch.isfinite(y).all()


def test_demucs_unet_residual_and_factory():
    model = build_model("demucs_unet", hidden=8, depth=2, bottleneck="gru", bottleneck_layers=1, residual=True)
    x = torch.randn(1, 1, 513)
    y = model(x)
    assert y.shape == x.shape
    assert count_parameters(model) > 0


@pytest.mark.parametrize("length", [512, 1001, 4000])
def test_deeper_denoiser_exact_length(length):
    model = DeeperDenoiser(hidden=8, kernel_size=31)
    x = torch.randn(2, 1, length)
    y = model(x)
    assert y.shape == x.shape
    assert torch.isfinite(y).all()


def test_losses_and_backward():
    model = DemucsUNet1D(hidden=8, depth=2, bottleneck="gru", bottleneck_layers=1)
    criterion = CombinedDenoiseLoss(l1_weight=1.0, mrstft_weight=1.0, sisdr_weight=0.05)

    clean = torch.randn(2, 1, 2048)
    noisy = clean + 0.1 * torch.randn_like(clean)
    pred = model(noisy)
    loss = criterion(pred, clean)
    assert torch.isfinite(loss)
    loss.backward()

    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert any(g is not None and torch.norm(g) > 0 for g in grads)

    parts = criterion.breakdown(pred, clean)
    assert set(parts.keys()) == {"total", "l1", "mrstft", "sisdr_loss"}


def test_short_signal_mrstft_and_sisdr():
    mrstft = MultiResolutionSTFTLoss()
    sisdr = SISDRLoss()
    a = torch.randn(2, 1, 128)
    b = a + 0.05 * torch.randn_like(a)
    assert torch.isfinite(mrstft(b, a))
    assert torch.isfinite(sisdr(b, a))


def test_metrics_behavior():
    t = np.linspace(0, 1.0, 16000, endpoint=False)
    clean = 0.5 * np.sin(2 * np.pi * 440 * t)
    scaled = clean * 2.0
    noisy = clean + 0.1 * np.random.default_rng(0).standard_normal(len(t))

    # Identical signal has very high SNR and SI-SDR
    assert compute_snr(clean, clean) > 80.0
    assert compute_si_sdr(clean, clean) > 80.0

    # Scaled signal stays invariant under SI-SDR but drops under SNR
    assert compute_si_sdr(clean, scaled) > 80.0
    assert compute_snr(clean, scaled) < 5.0

    all_m = compute_all_metrics(clean, clean * 0.99, sr=16000, noisy=noisy, include_optional=False)
    assert all_m["snr_improvement_db"] > 0.0
    assert all_m["si_sdr_improvement_db"] > 0.0


@pytest.mark.parametrize("sig_type", SIGNAL_TYPES)
@pytest.mark.parametrize("noise_type", NOISE_TYPES)
def test_synthetic_sample_types(sig_type, noise_type):
    clean, noisy, meta = create_noisy_sample(
        sr=8000,
        duration_s=0.5,
        snr_db=5.0,
        noise_type=noise_type,
        signal_type=sig_type,
        rng=np.random.default_rng(123),
    )
    assert clean.shape == (4000,)
    assert noisy.shape == (4000,)
    assert np.isfinite(clean).all() and np.isfinite(noisy).all()
    assert meta["signal_type"] == sig_type
    assert meta["noise_type"] == noise_type


def test_mix_at_snr_accuracy():
    rng = np.random.default_rng(7)
    t = np.linspace(0, 1.0, 16000, endpoint=False)
    clean = 0.3 * np.sin(2 * np.pi * 300 * t).astype(np.float32)
    noise = rng.standard_normal(16000).astype(np.float32)
    for target_snr in (-2.0, 5.0, 12.0):
        c, n = mix_at_snr(clean, noise, target_snr)
        measured = compute_snr(c, n)
        assert abs(measured - target_snr) < 0.2


def test_paired_and_dynamic_datasets(tmp_path):
    # Paired synthetic dataset
    ds_dir = tmp_path / "paired"
    generate_dataset(ds_dir, num_samples=6, sr=8000, duration_s=0.5, seed=42)
    assert (ds_dir / "metadata.csv").exists()

    train_ds, val_ds = build_datasets(ds_dir, sr=8000, val_split=0.33, seed=42)
    assert isinstance(train_ds, PairedAudioDataset)
    assert len(train_ds) + len(val_ds) == 6
    clean, noisy = train_ds[0]
    assert clean.shape == (1, 4000)
    assert noisy.shape == (1, 4000)

    # Dynamic mixing dataset (real folder mode with clean WAVs + noise WAVs)
    clean_dir = tmp_path / "clean_only"
    noise_dir = tmp_path / "noise_only"
    for i in range(4):
        c, n, _ = create_noisy_sample(sr=8000, duration_s=0.75, rng=np.random.default_rng(i))
        save_audio(clean_dir / f"c_{i}.wav", c, sr=8000)
        save_audio(noise_dir / f"n_{i}.wav", n - c, sr=8000)

    dyn_train, dyn_val = build_datasets(
        clean_dir, noise_dir=noise_dir, sr=8000, segment_samples=4000, val_split=0.25, seed=42
    )
    assert isinstance(dyn_train, DynamicMixDataset)
    assert len(dyn_train) + len(dyn_val) == 4
    c_t, n_t = dyn_train[0]
    assert c_t.shape == (1, 4000)
    assert n_t.shape == (1, 4000)


def test_overlap_add_and_checkpoint_roundtrip(tmp_path):
    model = DemucsUNet1D(hidden=8, depth=2, bottleneck="gru", bottleneck_layers=1)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    ckpt_path = tmp_path / "best.pt"
    save_checkpoint(
        ckpt_path,
        model=model,
        optimizer=opt,
        scheduler=None,
        epoch=3,
        best_val_loss=0.42,
        model_name="demucs_unet",
        model_config={
            "hidden": 8,
            "depth": 2,
            "bottleneck": "gru",
            "bottleneck_layers": 1,
        },
        sr=8000,
    )

    loaded, sr, meta = load_model_from_checkpoint(ckpt_path, device=torch.device("cpu"))
    assert sr == 8000
    assert meta["model_name"] == "demucs_unet"

    # Longer than chunk_s=0.5s to exercise overlap-add crossfading
    noisy = np.random.default_rng(0).standard_normal(12345).astype(np.float32) * 0.2
    denoised = denoise_waveform(loaded, noisy, device=torch.device("cpu"), sr=8000, chunk_s=0.5, overlap_s=0.1)
    assert denoised.shape == noisy.shape
    assert np.isfinite(denoised).all()

    # Legacy raw state_dict compatibility
    legacy_model = DeeperDenoiser(hidden=64, kernel_size=31)
    legacy_path = tmp_path / "legacy.pth"
    torch.save(legacy_model.state_dict(), legacy_path)
    loaded_legacy, _, legacy_meta = load_model_from_checkpoint(legacy_path, device=torch.device("cpu"))
    assert legacy_meta["model_name"] == "deeper_cnn"
    out_legacy = denoise_waveform(loaded_legacy, noisy[:1000], device=torch.device("cpu"), sr=16000)
    assert out_legacy.shape == (1000,)


def test_plotting_figures(tmp_path):
    clean, noisy, _ = create_noisy_sample(sr=8000, duration_s=0.5, rng=np.random.default_rng(1))
    denoised = clean + 0.02 * np.random.default_rng(2).standard_normal(len(clean)).astype(np.float32)
    metrics = compute_all_metrics(clean, denoised, sr=8000, noisy=noisy, include_optional=False)

    wf = create_waveform_figure(noisy, denoised, clean=clean, sr=8000, metrics=metrics)
    sp = create_spectrogram_figure(noisy, denoised, clean=clean, sr=8000)
    plt.close(wf)
    plt.close(sp)

    csv_path = tmp_path / "metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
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
        )
        w.writerow([1, 3e-4, 0.8, 0.7, 0.2, 0.5, 5.0, 2.0, 4.5, 1.8])
        w.writerow([2, 2e-4, 0.6, 0.5, 0.15, 0.35, 8.0, 5.0, 7.2, 4.5])
    tc = create_training_curves_figure(csv_path)
    plt.close(tc)


def test_prepare_voicebank_and_zero_val_split(tmp_path):
    from prepare_voicebank import prepare_voicebank_demand
    from utils import load_audio

    raw = tmp_path / "raw_vbd"
    out = tmp_path / "vbd_16k"
    rng = np.random.default_rng(11)

    for split_c, split_n, count in [
        ("clean_trainset_28spk_wav", "noisy_trainset_28spk_wav", 3),
        ("clean_testset_wav", "noisy_testset_wav", 2),
    ]:
        for i in range(count):
            c, n, _ = create_noisy_sample(sr=48000, duration_s=0.1, rng=rng)
            save_audio(raw / split_c / f"p_{i:03d}.wav", c, sr=48000)
            save_audio(raw / split_n / f"p_{i:03d}.wav", n, sr=48000)

    prepare_voicebank_demand(raw, out, target_sr=16000)
    assert (out / "manifest.csv").exists()

    # Resampled to 16 kHz mono
    c_16k, sr = load_audio(out / "train" / "clean" / "p_000.wav", target_sr=None, mono=False)
    assert sr == 16000
    assert c_16k.ndim == 1
    assert abs(len(c_16k) - 1600) <= 2

    # val_split=0.0 keeps ALL files in train_ds (doesn't hold out 1)
    tr_ds, va_ds = build_datasets(out / "train", sr=16000, val_split=0.0, seed=0)
    te_ds, _ = build_datasets(out / "test", sr=16000, val_split=0.0, seed=0)
    assert len(tr_ds) == 3
    assert len(va_ds) == 3  # falls back to train_files when empty, leaving train intact
    assert len(te_ds) == 2


@pytest.mark.parametrize("length", [127, 511, 512, 1001, 4000])
def test_stft_mask_denoiser_exact_length(length):
    model = build_model("stft_mask", hidden=8, depth=3, rnn_hidden=32, rnn_layers=1)
    x = torch.randn(2, 1, length)
    y = model(x)
    assert y.shape == x.shape
    assert torch.isfinite(y).all()


def test_stft_mask_denoiser_backward_and_roundtrip(tmp_path):
    cfg = {"n_fft": 512, "hop_length": 128, "win_length": 512, "hidden": 8, "depth": 3, "rnn_hidden": 32, "rnn_layers": 1}
    model = build_model("stft_mask", **cfg)
    criterion = CombinedDenoiseLoss(l1_weight=10.0, mrstft_weight=0.1, sisdr_weight=0.0)

    # Identity init stays close to noisy input
    clean = torch.randn(2, 1, 2048) * 0.2
    noisy = clean + 0.05 * torch.randn_like(clean)
    with torch.no_grad():
        init_out = model(noisy)
    assert (init_out - noisy).abs().mean().item() < 0.05

    # Gradient flow works cleanly
    pred = model(noisy)
    loss = criterion(pred, clean)
    assert torch.isfinite(loss)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert any(g is not None and torch.norm(g) > 0 for g in grads)

    # Save/load roundtrip + overlap-add
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    ckpt_path = tmp_path / "stft_best.pt"
    save_checkpoint(
        ckpt_path, model=model, optimizer=opt, scheduler=None, epoch=1,
        best_val_loss=float(loss.item()), model_name="stft_mask", model_config=cfg, sr=8000,
    )
    loaded, sr, meta = load_model_from_checkpoint(ckpt_path, device=torch.device("cpu"))
    assert meta["model_name"] == "stft_mask"
    assert sr == 8000
    long_noisy = np.random.default_rng(0).standard_normal(9001).astype(np.float32) * 0.2
    out = denoise_waveform(loaded, long_noisy, device=torch.device("cpu"), sr=8000, chunk_s=0.5, overlap_s=0.1)
    assert out.shape == long_noisy.shape
    assert np.isfinite(out).all()


