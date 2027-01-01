# LLM-Denoiser

End-to-end deep learning audio denoising toolkit built with PyTorch.

## Key Features
- **Multi-scale 1D U-Net (`DemucsUNet1D`)**: Encoder–decoder waveform architecture with `GroupNorm`, `GELU`, 1×1 GLU gating, skip connections, optional bidirectional GRU/LSTM bottleneck, and **exact input/output length preservation** for any duration. Also retains a fixed [`DeeperDenoiser`](model.py) baseline.
- **Hybrid Data Pipeline (`data.py`)**:
  - **Synthetic generator**: multi-harmonic tones, chirps, speech-like formant bursts, and mixed tones corrupted by `white`, `pink`, `brown`, `hum`, and `impulse` noise across randomized SNRs (`metadata.csv` included).
  - **Real WAV paired folder mode**: auto-detected `<data_dir>/clean/` & `<data_dir>/noisy/` with random cropping, gain, and polarity augmentation.
  - **Dynamic clean + noise mixing**: pass a clean WAV folder (and optional `--noise-dir`) to mix noisy pairs on the fly at random SNRs.
- **Modern Loss & Metrics (`losses.py`, `metrics.py`)**:
  - Combined time-domain **L1 + Multi-Resolution STFT + SI-SDR** loss.
  - Evaluation metrics: **SNR**, **SI-SDR**, **Segmental SNR**, **RMSE**, improvements over noisy input, and optional **STOI / PESQ** when `pystoi` / `pesq` are installed.
- **Production-Ready Training (`train.py`)**: CLI args, train/val split, AdamW, cosine LR decay with warmup, gradient clipping, CUDA AMP, best/last checkpointing with embedded model config, CSV metrics logging, optional TensorBoard, resume support, and early stopping.
- **Arbitrary-Length Inference (`infer.py`)**: Overlap-add chunked inference, automatic resampling to the model's sample rate, batch directory mode, optional reference metric scoring, and legacy raw `state_dict` compatibility.
- **Visualizations & Interactive Studio (`plot_audio_charts.py`, `app.py`)**: Waveform/spectrogram/residual comparisons, training curves from `metrics.csv`, and a **Gradio web demo** with audio upload/recording plus a Synthetic Lab tab.

## Project Layout
```text
├── app.py                  # Interactive Gradio web demo UI
├── data.py                 # Synthetic generator + paired & dynamic real WAV datasets
├── infer.py                # CLI overlap-add inference (single file, batch dir, demo)
├── losses.py               # STFT, Multi-Resolution STFT, SI-SDR & combined loss
├── metrics.py              # SNR, SI-SDR, Segmental SNR, RMSE (+ optional STOI/PESQ)
├── model.py                # DemucsUNet1D & fixed DeeperDenoiser baseline
├── plot_audio_charts.py    # Waveforms, spectrograms, removed residual & training curves
├── train.py                # CLI training loop with validation, scheduling & checkpointing
├── utils.py                # Device selection, seeding, JSON config & audio I/O
└── tests/
    └── test_pipeline.py    # Pytest unit & integration smoke tests
```

## Quickstart

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Prepare a Dataset
Generate a diverse synthetic dataset:
```bash
python data.py --mode synthetic --output-dir denoiser_dataset --num-samples 1000 --snr-min -2 --snr-max 15
```
Or inspect an existing real WAV dataset:
```bash
# Paired folder mode (expects clean/ and noisy/ subfolders)
python data.py --mode inspect --output-dir /path/to/paired_wavs

# Dynamic clean + noise mixing mode
python data.py --mode inspect --output-dir /path/to/clean_wavs --noise-dir /path/to/noise_wavs
```

### 3. Train the Model
```bash
python train.py \
  --data-dir denoiser_dataset \
  --save-dir denoiser_checkpoints \
  --model demucs_unet \
  --epochs 20 \
  --batch-size 16 \
  --lr 3e-4
```
For dynamic real-audio training:
```bash
python train.py --data-dir /path/to/clean_wavs --noise-dir /path/to/noise_wavs --amp
```
Resume from a checkpoint:
```bash
python train.py --resume denoiser_checkpoints/last.pt --epochs 40
```

### 4. Run Inference
Run on a matched synthetic demo pair:
```bash
python infer.py --demo --checkpoint denoiser_checkpoints/best.pt --output denoised_output.wav
```
Run on your own file (with optional clean reference for metrics) or batch directory:
```bash
python infer.py --input noisy.wav --output denoised.wav --clean clean.wav --checkpoint denoiser_checkpoints/best.pt
python infer.py --input noisy_dir/ --output denoised_dir/ --checkpoint denoiser_checkpoints/best.pt
```

### 5. Visualize Results & Training Curves
```bash
python plot_audio_charts.py \
  --clean test_clean_sample.wav \
  --noisy test_noisy_sample.wav \
  --denoised denoised_output.wav \
  --metrics-csv denoiser_checkpoints/metrics.csv
```
Outputs `audio_waveforms.png`, `spectrogram_comparison.png` (including the removed-noise residual), and `training_curves.png`.

### 6. Launch Interactive Web Demo
```bash
python app.py --checkpoint denoiser_checkpoints/best.pt
```

### 7. Run Tests
```bash
pytest -v
```
Tests also run automatically via GitHub Actions ([.github/workflows/ci.yml](.github/workflows/ci.yml)) on every push and pull request to `main`.

## Real Speech Dataset (VoiceBank+DEMAND)
Use [prepare_voicebank.py](prepare_voicebank.py) to extract, match, validate, and resample 48 kHz VoiceBank+DEMAND archives to 16 kHz mono WAV:
```bash
# Print download link & expected layout
python prepare_voicebank.py --download-info

# Extract archives and resample to 16 kHz
python prepare_voicebank.py --raw-dir raw_vbd --output-dir vbd_16k --extract-zips --target-sr 16000

# Train on train/ and validate on held-out test/
python train.py --data-dir vbd_16k/train --val-dir vbd_16k/test --save-dir vbd_checkpoints --epochs 40 --amp
```

## Synthetic CPU Benchmark
20-epoch run on 600 synthetic 1s clips (`540` train / `60` val, SNR `-2..12 dB`, CPU-only) using residual [`DemucsUNet1D`](model.py) (`--hidden 24 --depth 4 --bottleneck gru --bottleneck-layers 1 --lr 1e-3`, default `--l1-weight 10.0 --mrstft-weight 0.1`):

| Split / Noise Type | Input SNR | Output SNR | ΔSNR | ΔSI-SDR |
| --- | ---: | ---: | ---: | ---: |
| **Overall val (n=60)** | 4.48 dB | **12.00 dB** | **+7.52 dB** | **+7.44 dB** |
| brown (n=15) | 3.46 dB | 16.75 dB | +13.29 dB | +13.52 dB |
| hum (n=13) | 5.00 dB | 17.96 dB | +12.96 dB | +13.09 dB |
| pink (n=14) | 3.07 dB | 7.99 dB | +4.92 dB | +4.66 dB |
| white (n=8) | 6.83 dB | 7.67 dB | +0.84 dB | +0.51 dB |
| impulse (n=10) | 5.44 dB | 6.19 dB | +0.76 dB | +0.39 dB |

> Residual prediction (`out = x + delta` with small-scale last-layer initialization) is enabled by default so training improves monotonically from the noisy baseline rather than collapsing toward silence. Pass `--no-residual` to disable.

## Optional Enhancements
Install optional packages for perceptual speech metrics and TensorBoard:
```bash
pip install pystoi pesq tensorboard
```

