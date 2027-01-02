# Deploying LLM-Denoiser Web Studio

## Option 1: Hugging Face Spaces (Free CPU, Recommended)
1. Train a real-speech checkpoint using [`notebooks/train_real_speech_gpu.ipynb`](notebooks/train_real_speech_gpu.ipynb) (or [prepare_voicebank.py](prepare_voicebank.py) + `train.py --amp`).
2. Create a new Space on Hugging Face choosing **Gradio** (or **Docker** using the repo's `Dockerfile`).
3. Upload the repository files plus your trained `best.pt` placed at `denoiser_checkpoints/best.pt`.
4. Add `requirements.txt` (Gradio SDK reads it automatically) — or use the included `Dockerfile` which installs CPU PyTorch, `libsndfile1`, `ffmpeg`, `gradio`, and `pystoi`.
5. The app reads `GRADIO_SERVER_NAME` and `PORT` environment variables automatically.

## Option 2: Docker (Local or Cloud)
```bash
docker build -t llm-denoiser .
docker run --rm -p 7860:7860 \
  -v "$(pwd)/denoiser_checkpoints:/app/denoiser_checkpoints:ro" \
  llm-denoiser
```
Then open `http://localhost:7860`.

## Notes for Public Demos
- `app.py` includes a **Quick Try (1-Click Presets)** tab, **Upload / Record Audio**, **Compare Models (A/B)**, and **Synthetic Lab**, plus an expandable **Known Limitations** card.
- Because `pystoi` is optional, install it (`pip install pystoi`) if you want STOI speech intelligibility scores shown in the UI metrics table.
