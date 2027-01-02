"""Interactive Gradio Web Studio for LLM-Denoiser.

NOTE: Despite the repository name, LLM-Denoiser is a deep learning **audio
denoising** neural network (not a text LLM). It supports both:
- `STFTMaskDenoiser` (Time-Frequency CRN with Complex Ratio Masking)
- `DemucsUNet1D` (Multi-scale 1D Waveform U-Net with GLU + BiGRU)

Launch:
    python app.py --checkpoint denoiser_checkpoints_stft_600/best.pt
"""

import argparse
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from data import NOISE_TYPES, SIGNAL_TYPES, SR, create_noisy_sample
from infer import denoise_waveform, load_model_from_checkpoint
from metrics import compute_all_metrics
from plot_audio_charts import create_spectrogram_figure, create_waveform_figure
from utils import get_device

SAMPLE_PRESETS: Dict[str, Dict] = {
    "Formant Burst (speech-like) + White Noise (3 dB)": {
        "signal_type": "formant_burst",
        "noise_type": "white",
        "snr_db": 3.0,
        "duration_s": 2.0,
        "seed": 101,
    },
    "Harmonic Tone + Powerline Hum (2 dB)": {
        "signal_type": "harmonic",
        "noise_type": "hum",
        "snr_db": 2.0,
        "duration_s": 2.0,
        "seed": 202,
    },
    "Harmonic Tone + Brown Noise (2 dB)": {
        "signal_type": "harmonic",
        "noise_type": "brown",
        "snr_db": 2.0,
        "duration_s": 2.0,
        "seed": 303,
    },
    "Chirp Signal + Pink Noise (4 dB)": {
        "signal_type": "chirp",
        "noise_type": "pink",
        "snr_db": 4.0,
        "duration_s": 2.0,
        "seed": 404,
    },
    "Harmonic Tone + Impulse Clicks (3 dB)": {
        "signal_type": "harmonic",
        "noise_type": "impulse",
        "snr_db": 3.0,
        "duration_s": 2.0,
        "seed": 505,
    },
}


def _discover_checkpoints(default_ckpt: Optional[str] = None) -> List[str]:
    found: List[str] = []
    if default_ckpt and Path(default_ckpt).exists():
        found.append(str(default_ckpt))
    for pattern in ("best.pt", "*.pt", "*.pth"):
        for p in sorted(Path(".").rglob(pattern)):
            s = str(p)
            if s not in found and ".git" not in s and ".pytest_cache" not in s:
                found.append(s)
    return found


def _format_metrics_rows(metrics: Optional[Dict[str, float]]) -> List[List[str]]:
    if not metrics:
        return [["Info", "Upload a clean reference file to compute SNR / SI-SDR / STOI metrics."]]
    rows = [
        ["Input SNR (dB)", f"{metrics['input_snr_db']:.2f}"],
        ["Denoised SNR (dB)", f"{metrics['snr_db']:.2f}"],
        ["SNR Improvement (dB)", f"{metrics['snr_improvement_db']:+.2f}"],
        ["Input SI-SDR (dB)", f"{metrics['input_si_sdr_db']:.2f}"],
        ["Denoised SI-SDR (dB)", f"{metrics['si_sdr_db']:.2f}"],
        ["SI-SDR Improvement (dB)", f"{metrics['si_sdr_improvement_db']:+.2f}"],
        ["Segmental SNR (dB)", f"{metrics['seg_snr_db']:.2f}"],
        ["RMSE", f"{metrics['rmse']:.5f}"],
    ]
    if "stoi" in metrics:
        rows.append(["STOI (speech intelligibility)", f"{metrics['stoi']:.3f}"])
    if "pesq" in metrics:
        rows.append(["PESQ", f"{metrics['pesq']:.3f}"])
    return rows


def _to_int16_tuple(wave: np.ndarray, sr: int) -> Tuple[int, np.ndarray]:
    clipped = np.clip(wave, -1.0, 1.0)
    return (sr, (clipped * 32767.0).astype(np.int16))


def _normalize_gradio_audio(audio_tuple, target_sr: int) -> np.ndarray:
    sr_in, data = audio_tuple
    arr = np.asarray(data, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr.mean(axis=1)
    if np.issubdtype(np.asarray(data).dtype, np.integer):
        max_val = float(np.iinfo(np.asarray(data).dtype).max)
        arr = arr / max(max_val, 1.0)
    if int(sr_in) != target_sr:
        from utils import resample_audio

        arr = resample_audio(arr, int(sr_in), target_sr)
    return arr


def build_demo(default_checkpoint: Optional[str] = None, device_pref: str = "auto"):
    try:
        import gradio as gr
    except ImportError as exc:
        raise ImportError(
            "Gradio is required to run the interactive web UI. Install it with: pip install gradio"
        ) from exc

    device = get_device(device_pref)
    model_cache: Dict[str, Tuple] = {}

    def _get_model(ckpt_path: str):
        if not ckpt_path or not Path(ckpt_path).exists():
            raise gr.Error(
                f"Checkpoint not found: '{ckpt_path}'. Train a model with `python train.py` "
                "or select a valid checkpoint from the dropdown."
            )
        if ckpt_path not in model_cache:
            model_cache[ckpt_path] = load_model_from_checkpoint(ckpt_path, device=device)
        return model_cache[ckpt_path]

    def _run_pair(ckpt_path: str, clean: np.ndarray, noisy: np.ndarray, chunk_s: float, peak_norm: bool):
        model, sr, meta = _get_model(ckpt_path)
        denoised = denoise_waveform(model, noisy, device=device, sr=sr, chunk_s=chunk_s)
        if peak_norm:
            peak = float(np.max(np.abs(denoised))) if denoised.size else 0.0
            if peak > 1e-8:
                denoised = denoised / peak * 0.99
        metrics = compute_all_metrics(clean, denoised, sr=sr, noisy=noisy) if clean is not None else None
        wf_fig = create_waveform_figure(noisy, denoised, clean=clean, sr=sr, metrics=metrics)
        sp_fig = create_spectrogram_figure(noisy, denoised, clean=clean, sr=sr)
        status = f"Model: **`{meta.get('model_name')}`** | SR: `{sr} Hz` | Device: `{device}`"
        return denoised, sr, wf_fig, sp_fig, metrics, status

    def run_upload_denoise(
        ckpt_path: str,
        noisy_audio,
        clean_audio,
        chunk_s: float,
        peak_norm: bool,
    ):
        if noisy_audio is None:
            raise gr.Error("Please upload or record a noisy audio clip.")
        model, sr, _ = _get_model(ckpt_path)
        noisy = _normalize_gradio_audio(noisy_audio, sr)
        clean = _normalize_gradio_audio(clean_audio, sr) if clean_audio is not None else None
        denoised, sr, wf_fig, sp_fig, metrics, status = _run_pair(
            ckpt_path, clean, noisy, chunk_s, peak_norm
        )
        return (
            _to_int16_tuple(denoised, sr),
            wf_fig,
            sp_fig,
            _format_metrics_rows(metrics),
            status,
        )

    def run_preset_sample(ckpt_path: str, preset_name: str, chunk_s: float, peak_norm: bool):
        if preset_name not in SAMPLE_PRESETS:
            raise gr.Error(f"Unknown preset: {preset_name}")
        p = SAMPLE_PRESETS[preset_name]
        _, sr, _ = _get_model(ckpt_path)
        rng = np.random.default_rng(p["seed"])
        clean, noisy, _ = create_noisy_sample(
            sr=sr,
            duration_s=p["duration_s"],
            snr_db=p["snr_db"],
            noise_type=p["noise_type"],
            signal_type=p["signal_type"],
            rng=rng,
        )
        denoised, sr, wf_fig, sp_fig, metrics, status = _run_pair(
            ckpt_path, clean, noisy, chunk_s, peak_norm
        )
        return (
            _to_int16_tuple(clean, sr),
            _to_int16_tuple(noisy, sr),
            _to_int16_tuple(denoised, sr),
            wf_fig,
            sp_fig,
            _format_metrics_rows(metrics),
            f"Preset: *{preset_name}* | {status}",
        )

    def run_synthetic_lab(
        ckpt_path: str,
        signal_type: str,
        noise_type: str,
        snr_db: float,
        duration_s: float,
    ):
        _, sr, _ = _get_model(ckpt_path)
        clean, noisy, info = create_noisy_sample(
            sr=sr,
            duration_s=duration_s,
            snr_db=snr_db,
            noise_type=noise_type,
            signal_type=signal_type,
        )
        denoised, sr, wf_fig, sp_fig, metrics, status = _run_pair(
            ckpt_path, clean, noisy, chunk_s=4.0, peak_norm=False
        )
        return (
            _to_int16_tuple(clean, sr),
            _to_int16_tuple(noisy, sr),
            _to_int16_tuple(denoised, sr),
            wf_fig,
            sp_fig,
            _format_metrics_rows(metrics),
            f"Generated `{info['signal_type']}` + `{info['noise_type']}` @ `{info['snr_db']} dB` | {status}",
        )

    def run_compare_models(
        ckpt_a: str,
        ckpt_b: str,
        preset_name: str,
        uploaded_noisy,
        uploaded_clean,
    ):
        if not ckpt_a or not ckpt_b:
            raise gr.Error("Please select two checkpoints to compare.")
        m_a, sr_a, meta_a = _get_model(ckpt_a)
        m_b, sr_b, meta_b = _get_model(ckpt_b)

        if uploaded_noisy is not None:
            noisy_a = _normalize_gradio_audio(uploaded_noisy, sr_a)
            noisy_b = _normalize_gradio_audio(uploaded_noisy, sr_b)
            clean_a = _normalize_gradio_audio(uploaded_clean, sr_a) if uploaded_clean is not None else None
            clean_b = _normalize_gradio_audio(uploaded_clean, sr_b) if uploaded_clean is not None else None
        else:
            p = SAMPLE_PRESETS[preset_name]
            rng_a = np.random.default_rng(p["seed"])
            clean_a, noisy_a, _ = create_noisy_sample(
                sr=sr_a, duration_s=p["duration_s"], snr_db=p["snr_db"],
                noise_type=p["noise_type"], signal_type=p["signal_type"], rng=rng_a,
            )
            rng_b = np.random.default_rng(p["seed"])
            clean_b, noisy_b, _ = create_noisy_sample(
                sr=sr_b, duration_s=p["duration_s"], snr_db=p["snr_db"],
                noise_type=p["noise_type"], signal_type=p["signal_type"], rng=rng_b,
            )

        out_a = denoise_waveform(m_a, noisy_a, device=device, sr=sr_a)
        out_b = denoise_waveform(m_b, noisy_b, device=device, sr=sr_b)

        rows: List[List[str]] = []
        if clean_a is not None and clean_b is not None:
            ma = compute_all_metrics(clean_a, out_a, sr=sr_a, noisy=noisy_a)
            mb = compute_all_metrics(clean_b, out_b, sr=sr_b, noisy=noisy_b)
            rows = [
                ["Input SNR (dB)", f"{ma['input_snr_db']:.2f}", f"{mb['input_snr_db']:.2f}"],
                ["Output SNR (dB)", f"{ma['snr_db']:.2f}", f"{mb['snr_db']:.2f}"],
                ["ΔSNR (dB)", f"{ma['snr_improvement_db']:+.2f}", f"{mb['snr_improvement_db']:+.2f}"],
                ["ΔSI-SDR (dB)", f"{ma['si_sdr_improvement_db']:+.2f}", f"{mb['si_sdr_improvement_db']:+.2f}"],
                ["Segmental SNR (dB)", f"{ma['seg_snr_db']:.2f}", f"{mb['seg_snr_db']:.2f}"],
                ["RMSE", f"{ma['rmse']:.5f}", f"{mb['rmse']:.5f}"],
            ]
            if "stoi" in ma and "stoi" in mb:
                rows.append(["STOI", f"{ma['stoi']:.3f}", f"{mb['stoi']:.3f}"])
        else:
            rows = [["Info", "Provide a clean reference (or use a preset) to compute metrics.", "—"]]

        label_a = f"{meta_a.get('model_name')} ({Path(ckpt_a).parent.name})"
        label_b = f"{meta_b.get('model_name')} ({Path(ckpt_b).parent.name})"
        sp_a = create_spectrogram_figure(noisy_a, out_a, clean=clean_a, sr=sr_a)
        sp_b = create_spectrogram_figure(noisy_b, out_b, clean=clean_b, sr=sr_b)
        status = f"Compared **{label_a}** vs **{label_b}** on `{device}`"
        return (
            _to_int16_tuple(noisy_a, sr_a),
            _to_int16_tuple(out_a, sr_a),
            _to_int16_tuple(out_b, sr_b),
            rows,
            sp_a,
            sp_b,
            status,
        )

    ckpts = _discover_checkpoints(default_checkpoint)
    initial_ckpt = ckpts[0] if ckpts else (default_checkpoint or "denoiser_checkpoints/best.pt")
    second_ckpt = ckpts[1] if len(ckpts) > 1 else initial_ckpt

    with gr.Blocks(title="LLM-Denoiser Audio Studio") as demo:
        gr.Markdown(
            "# LLM-Denoiser — Deep Learning Audio Denoising Studio\n"
            "*Note: This is an audio signal-processing neural network (not a text LLM). "
            "Switch between **Time-Frequency Complex Ratio Masking (`STFTMaskDenoiser`)** "
            "and **1D Waveform U-Net (`DemucsUNet1D`)** checkpoints below.*"
        )

        with gr.Accordion("Known Limitations & Real-Speech Training", open=False):
            gr.Markdown(
                "- **Sample rate / channels**: Audio is resampled to mono `16 kHz` (matching the checkpoint).\n"
                "- **Training data**: Bundled/default CPU benchmark checkpoints are trained on *synthetic* tones, "
                "chirps, and formant bursts — for real human voice memos, train on real speech using "
                "`notebooks/train_real_speech_gpu.ipynb` (LibriSpeech + ESC-50) or `prepare_voicebank.py` "
                "(VoiceBank+DEMAND) and select that `best.pt` checkpoint.\n"
                "- **Best performance**: Strongest on stationary hum, low-frequency rumble (brown/pink noise), "
                "and moderate SNRs. Heavy clipping, strong room reverb, or overlapping voices remain challenging."
            )

        with gr.Row():
            ckpt_box = gr.Dropdown(
                choices=ckpts or [initial_ckpt],
                value=initial_ckpt,
                allow_custom_value=True,
                label="Active Model Checkpoint (.pt / .pth)",
            )
            refresh_btn = gr.Button("Refresh Checkpoints", scale=0)
            status_md = gr.Markdown(f"Ready | Device: `{device}`")

        refresh_btn.click(
            fn=lambda: gr.update(choices=_discover_checkpoints(default_checkpoint) or [initial_ckpt]),
            outputs=ckpt_box,
        )

        with gr.Tabs():
            with gr.Tab("Quick Try (1-Click Presets)"):
                preset_dd = gr.Dropdown(
                    choices=list(SAMPLE_PRESETS.keys()),
                    value=list(SAMPLE_PRESETS.keys())[0],
                    label="Pick a Sample Noisy Clip",
                )
                with gr.Row():
                    p_chunk = gr.Slider(1.0, 10.0, value=4.0, step=0.5, label="Chunk Size (s)")
                    p_norm = gr.Checkbox(value=False, label="Peak Normalize Output")
                    p_btn = gr.Button("Run Preset Demo", variant="primary")
                with gr.Row():
                    p_clean = gr.Audio(label="Clean Reference", type="numpy")
                    p_noisy = gr.Audio(label="Noisy Input", type="numpy")
                    p_out = gr.Audio(label="Denoised Output", type="numpy")
                p_metrics = gr.Dataframe(headers=["Metric", "Value"], datatype=["str", "str"], label="Objective Metrics")
                p_wf = gr.Plot(label="Waveform Comparison")
                p_sp = gr.Plot(label="Spectrogram & Removed Noise Residual")

                p_btn.click(
                    fn=run_preset_sample,
                    inputs=[ckpt_box, preset_dd, p_chunk, p_norm],
                    outputs=[p_clean, p_noisy, p_out, p_wf, p_sp, p_metrics, status_md],
                )

            with gr.Tab("Upload / Record Audio"):
                with gr.Row():
                    in_noisy = gr.Audio(label="Noisy Audio (Upload or Record)", type="numpy")
                    in_clean = gr.Audio(label="Optional Clean Reference (for Metrics)", type="numpy")
                with gr.Row():
                    chunk_slider = gr.Slider(1.0, 10.0, value=4.0, step=0.5, label="Chunk Size (s)")
                    norm_check = gr.Checkbox(value=False, label="Peak Normalize Output")
                    run_btn = gr.Button("Denoise Audio", variant="primary")
                out_audio = gr.Audio(label="Denoised Output", type="numpy")
                out_metrics = gr.Dataframe(headers=["Metric", "Value"], datatype=["str", "str"], label="Objective Metrics")
                out_wf = gr.Plot(label="Waveform Comparison")
                out_sp = gr.Plot(label="Spectrogram & Removed Noise Residual")

                run_btn.click(
                    fn=run_upload_denoise,
                    inputs=[ckpt_box, in_noisy, in_clean, chunk_slider, norm_check],
                    outputs=[out_audio, out_wf, out_sp, out_metrics, status_md],
                )

            with gr.Tab("Compare Models (A/B)"):
                with gr.Row():
                    ckpt_a = gr.Dropdown(
                        choices=ckpts or [initial_ckpt],
                        value=initial_ckpt,
                        allow_custom_value=True,
                        label="Model A Checkpoint",
                    )
                    ckpt_b = gr.Dropdown(
                        choices=ckpts or [second_ckpt],
                        value=second_ckpt,
                        allow_custom_value=True,
                        label="Model B Checkpoint",
                    )
                cmp_preset = gr.Dropdown(
                    choices=list(SAMPLE_PRESETS.keys()),
                    value=list(SAMPLE_PRESETS.keys())[0],
                    label="Sample Clip (used if no audio uploaded below)",
                )
                with gr.Row():
                    cmp_noisy_in = gr.Audio(label="Optional Noisy Upload", type="numpy")
                    cmp_clean_in = gr.Audio(label="Optional Clean Reference", type="numpy")
                cmp_btn = gr.Button("Compare A vs B", variant="primary")
                with gr.Row():
                    cmp_noisy_out = gr.Audio(label="Noisy Input", type="numpy")
                    cmp_out_a = gr.Audio(label="Model A Output", type="numpy")
                    cmp_out_b = gr.Audio(label="Model B Output", type="numpy")
                cmp_metrics = gr.Dataframe(
                    headers=["Metric", "Model A", "Model B"],
                    datatype=["str", "str", "str"],
                    label="Side-by-Side Metrics",
                )
                with gr.Row():
                    cmp_sp_a = gr.Plot(label="Model A Spectrogram")
                    cmp_sp_b = gr.Plot(label="Model B Spectrogram")

                cmp_btn.click(
                    fn=run_compare_models,
                    inputs=[ckpt_a, ckpt_b, cmp_preset, cmp_noisy_in, cmp_clean_in],
                    outputs=[cmp_noisy_out, cmp_out_a, cmp_out_b, cmp_metrics, cmp_sp_a, cmp_sp_b, status_md],
                )

            with gr.Tab("Synthetic Lab"):
                with gr.Row():
                    sig_dd = gr.Dropdown(list(SIGNAL_TYPES), value="harmonic", label="Signal Type")
                    noise_dd = gr.Dropdown(list(NOISE_TYPES), value="white", label="Noise Type")
                    snr_sl = gr.Slider(-5.0, 20.0, value=3.0, step=0.5, label="Input SNR (dB)")
                    dur_sl = gr.Slider(1.0, 5.0, value=2.0, step=0.5, label="Duration (s)")
                gen_btn = gr.Button("Generate & Denoise", variant="primary")
                with gr.Row():
                    syn_clean = gr.Audio(label="Clean", type="numpy")
                    syn_noisy = gr.Audio(label="Noisy", type="numpy")
                    syn_denoised = gr.Audio(label="Denoised", type="numpy")
                syn_metrics = gr.Dataframe(headers=["Metric", "Value"], datatype=["str", "str"], label="Objective Metrics")
                syn_wf = gr.Plot(label="Waveform Comparison")
                syn_sp = gr.Plot(label="Spectrogram & Removed Noise Residual")

                gen_btn.click(
                    fn=run_synthetic_lab,
                    inputs=[ckpt_box, sig_dd, noise_dd, snr_sl, dur_sl],
                    outputs=[syn_clean, syn_noisy, syn_denoised, syn_wf, syn_sp, syn_metrics, status_md],
                )

    return demo


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch the Gradio web demo for LLM-Denoiser.")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--host", default=os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "7860")))
    parser.add_argument("--share", action="store_true")
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    demo = build_demo(default_checkpoint=args.checkpoint, device_pref=args.device)
    demo.launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
