# LLM-Denoiser

End-to-end deep learning **audio denoising** toolkit built with PyTorch *(signal-processing neural networks, not a text LLM)*.

## Key Features
- **Time–Frequency CRN (`STFTMaskDenoiser`, Recommended)**: Compact Conv2d + BiGRU network applying a **Complex Ratio Mask** initialized near identity (`1 + 0j`). Strongly outperforms pure waveform models on broadband `white` and `impulse` noise with **3.5× fewer parameters**.
- **Multi-scale 1D U-Net (`DemucsUNet1D`)**: Encoder–decoder waveform architecture with `GroupNorm`, `GELU`, 1×1 GLU gating, skip connections, optional bidirectional GRU/LSTM bottleneck, residual output, and exact length preservation. Also retains a fixed [`DeeperDenoiser`](model.py) baseline.
- **Hybrid Data Pipeline (`data.py`, `prepare_voicebank.py`)**:
  - **Synthetic generator**: multi-harmonic tones, chirps, speech-like formant bursts, and mixed tones corrupted by `white`, `pink`, `brown`, `hum`, and `impulse` noise across randomized SNRs (`metadata.csv` included).
  - **Real WAV paired folder mode**: auto-detected `<data_dir>/clean/` & `<data_dir>/noisy/` with random cropping, gain, and polarity augmentation.
  - **Dynamic clean + noise mixing**: pass a clean WAV folder (and optional `--noise-dir`) to mix noisy pairs on the fly at random SNRs.
  - **VoiceBank+DEMAND prep**: [`prepare_voicebank.py`](prepare_voicebank.py) extracts, matches, and resamples 48 kHz archives to 16 kHz mono WAV.
- **Modern Loss & Metrics (`losses.py`, `metrics.py`)**:
  - Combined time-domain **L1 + Multi-Resolution STFT + optional SI-SDR** loss (balanced defaults: `--l1-weight 10.0 --mrstft-weight 0.1`).
  - Evaluation metrics: **SNR**, **SI-SDR**, **Segmental SNR**, **RMSE**, **STOI** (`pystoi`), improvements over noisy input, and optional **PESQ**.
- **Production-Ready Training (`train.py`)**: CLI args, train/val split or explicit `--val-dir`, AdamW, cosine LR decay with warmup, gradient clipping, CUDA AMP, self-contained `best.pt`/`last.pt` checkpoints, CSV metrics logging, optional TensorBoard, resume support, and early stopping.
- **Arbitrary-Length Inference (`infer.py`)**: Overlap-add chunked inference, automatic resampling, batch directory mode, optional reference metric scoring, and legacy raw `state_dict` compatibility.
- **Interactive Web Studio & Deployment (`app.py`, `Dockerfile`, `DEPLOYMENT.md`)**: Gradio Studio featuring **1-click preset clips**, **Upload / Record Audio**, **A/B Model Comparison**, **Synthetic Lab**, and an expandable **Known Limitations** card.

## Project Layout
```text
├── app.py                              # Interactive Gradio Web Studio (presets, A/B compare, lab)
├── data.py                             # Synthetic generator + paired & dynamic real WAV datasets
├── infer.py                            # CLI overlap-add inference (single file, batch dir, demo)
├── losses.py                           # STFT, Multi-Resolution STFT, SI-SDR & combined loss
├── metrics.py                          # SNR, SI-SDR, Segmental SNR, RMSE, STOI (+ optional PESQ)
├── model.py                            # STFTMaskDenoiser, DemucsUNet1D & DeeperDenoiser baseline
├── plot_audio_charts.py                # Waveforms, spectrograms, removed residual & training curves
├── prepare_voicebank.py                # VoiceBank+DEMAND archive extraction & 48→16 kHz prep
├── train.py                            # CLI training loop with validation, scheduling & checkpointing
├── utils.py                            # Device selection, seeding, JSON config & audio I/O
├── Dockerfile                          # CPU-ready container for Hugging Face Spaces / Docker
├── DEPLOYMENT.md                       # Hosting instructions (Hugging Face Spaces & Docker)
├── notebooks/
│   └── train_real_speech_gpu.ipynb     # Colab/Kaggle T4 GPU real-speech training (LibriSpeech + ESC-50)
└── tests/
    └── test_pipeline.py                # Pytest unit & integration smoke tests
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
Train the recommended **`STFTMaskDenoiser`**:
```bash
python train.py \
  --data-dir denoiser_dataset \
  --save-dir denoiser_checkpoints_stft \
  --model stft_mask \
  --hidden 16 \
  --depth 4 \
  --rnn-hidden 96 \
  --bottleneck-layers 1 \
  --epochs 10 \
  --batch-size 16 \
  --lr 2e-3
```
Or train **`DemucsUNet1D`**:
```bash
python train.py --data-dir denoiser_dataset --save-dir denoiser_checkpoints_demucs --model demucs_unet --epochs 20 --amp
```
For full real-speech GPU training (LibriSpeech `dev-clean` + ESC-50 noise), open [`notebooks/train_real_speech_gpu.ipynb`](notebooks/train_real_speech_gpu.ipynb) in Colab or Kaggle.

### 4. Run Inference
```bash
python infer.py --demo --checkpoint denoiser_checkpoints_stft/best.pt --output denoised_output.wav
python infer.py --input noisy.wav --output denoised.wav --clean clean.wav --checkpoint denoiser_checkpoints_stft/best.pt
python infer.py --input noisy_dir/ --output denoised_dir/ --checkpoint denoiser_checkpoints_stft/best.pt
```

### 5. Visualize Results & Training Curves
```bash
python plot_audio_charts.py \
  --clean test_clean_sample.wav \
  --noisy test_noisy_sample.wav \
  --denoised denoised_output.wav \
  --metrics-csv denoiser_checkpoints_stft/metrics.csv
```

### 6. Launch Interactive Web Studio
```bash
python app.py --checkpoint denoiser_checkpoints_stft/best.pt
```
See [DEPLOYMENT.md](DEPLOYMENT.md) to host it on Hugging Face Spaces or Docker.

### 7. Run Tests
```bash
pytest -v
```
Tests run automatically via GitHub Actions ([.github/workflows/ci.yml](.github/workflows/ci.yml)) on every push and pull request to `main`.

## Head-to-Head Synthetic Benchmark (600 clips, `n=60` val)
Same dataset (`540` train / `60` val, 1s @ 16 kHz, SNR `-2..12 dB`, CPU-only, `--l1-weight 10.0 --mrstft-weight 0.1`):

| Split / Noise Type | Input SNR | `DemucsUNet1D` (1.2M, 20 ep) | **`STFTMaskDenoiser` (346k, 10 ep)** | Δ vs Demucs |
| --- | ---: | ---: | ---: | ---: |
| **Overall val (n=60)** | 4.48 dB | 12.00 dB (+7.52 dB) | **20.81 dB (+16.32 dB)** | **+8.80 dB** |
| `hum` (n=13) | 5.00 dB | 17.96 dB (+12.96 dB) | **24.27 dB (+19.27 dB)** | +6.31 dB |
| `brown` (n=15) | 3.46 dB | 16.75 dB (+13.29 dB) | **22.31 dB (+18.84 dB)** | +5.55 dB |
| `pink` (n=14) | 3.07 dB | 7.99 dB (+4.92 dB) | **17.83 dB (+14.76 dB)** | +9.84 dB |
| `white` (n=8) | 6.83 dB | 7.67 dB (+0.84 dB) | **20.29 dB (+13.46 dB)** | **+12.62 dB** |
| `impulse` (n=10) | 5.44 dB | 6.19 dB (+0.76 dB) | **18.64 dB (+13.20 dB)** | **+12.44 dB** |
| Unseen 2s `white` demo | 3.00 dB | 3.88 dB (+0.88 dB) | **14.29 dB (+11.29 dB)** | **+10.41 dB** |

> Both architectures start near identity (`DemucsUNet1D` via `residual=True` with small-scale head init; `STFTMaskDenoiser` via complex mask initialized near `1 + 0j`) so training improves monotonically without amplitude collapse.

## Real Speech Dataset (VoiceBank+DEMAND)
Use [prepare_voicebank.py](prepare_voicebank.py) to extract, match, validate, and resample 48 kHz VoiceBank+DEMAND archives to 16 kHz mono WAV:
```bash
python prepare_voicebank.py --download-info
python prepare_voicebank.py --raw-dir raw_vbd --output-dir vbd_16k --extract-zips --target-sr 16000
python train.py --data-dir vbd_16k/train --val-dir vbd_16k/test --model stft_mask --epochs 40 --amp
```

## Optional Enhancements
```bash
pip install pesq tensorboard
```


