"""Interactive Gradio web demo UI for LLM-Denoiser.

Launch:
    python app.py --checkpoint denoiser_checkpoints/best.pt
"""

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from data import NOISE_TYPES, SIGNAL_TYPES, SR, create_noisy_sample
from infer import denoise_waveform, load_model_from_checkpoint
from metrics import compute_all_metrics
from plot_audio_charts import create_spectrogram_figure, create_waveform_figure
from utils import get_device


def _discover_checkpoints(default_ckpt: Optional[str] = None) -> List[str]:
    found: List[str] = []
    if default_ckpt and Path(default_ckpt).exists():
        found.append(str(default_ckpt))
    for pattern in ("*.pt", "*.pth"):
        for p in sorted(Path(".").rglob(pattern)):
            s = str(p)
            if s not in found and ".git" not in s:
                found.append(s)
    return found


def _format_metrics_rows(metrics: Optional[Dict[str, float]]) -> List[List[str]]:
    if not metrics:
        return [["Info", "Upload a clean reference file to compute SNR / SI-SDR metrics."]]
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
        rows.append(["STOI", f"{metrics['stoi']:.3f}"])
    if "pesq" in metrics:
        rows.append(["PESQ", f"{metrics['pesq']:.3f}"])
    return rows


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
                f"Checkpoint not found: '{ckpt_path}'. Train a model first with `python train.py`."
            )
        if ckpt_path not in model_cache:
            model_cache[ckpt_path] = load_model_from_checkpoint(ckpt_path, device=device)
        return model_cache[ckpt_path]

    def _normalize_gradio_audio(audio_tuple, target_sr: int) -> np.ndarray:
        sr_in, data = audio_tuple
        arr = np.asarray(data, dtype=np.float32)
        if arr.ndim == 2:
            arr = arr.mean(axis=1)
        if np.issubdtype(np.asarray(data).dtype, np.integer):
            max_val = float(np.iinfo(np.asarray(data).dtype).max)
            arr = arr / max(max_val, 1.0)
        if sr_in != target_sr:
            from utils import resample_audio

            arr = resample_audio(arr, int(sr_in), target_sr)
        return arr

    def _to_int16_tuple(wave: np.ndarray, sr: int) -> Tuple[int, np.ndarray]:
        clipped = np.clip(wave, -1.0, 1.0)
        return (sr, (clipped * 32767.0).astype(np.int16))

    def run_upload_denoise(
        ckpt_path: str,
        noisy_audio,
        clean_audio,
        chunk_s: float,
        peak_norm: bool,
    ):
        if noisy_audio is None:
            raise gr.Error("Please upload or record a noisy audio clip.")
        model, sr, meta = _get_model(ckpt_path)
        noisy = _normalize_gradio_audio(noisy_audio, sr)
        denoised = denoise_waveform(model, noisy, device=device, sr=sr, chunk_s=chunk_s)

        if peak_norm:
            peak = float(np.max(np.abs(denoised))) if denoised.size else 0.0
            if peak > 1e-8:
                denoised = denoised / peak * 0.99

        clean = _normalize_gradio_audio(clean_audio, sr) if clean_audio is not None else None
        metrics = compute_all_metrics(clean, denoised, sr=sr, noisy=noisy) if clean is not None else None
        wf_fig = create_waveform_figure(noisy, denoised, clean=clean, sr=sr, metrics=metrics)
        sp_fig = create_spectrogram_figure(noisy, denoised, clean=clean, sr=sr)
        status = f"Model: {meta.get('model_name')} | SR: {sr} Hz | Device: {device}"
        return (
            _to_int16_tuple(denoised, sr),
            wf_fig,
            sp_fig,
            _format_metrics_rows(metrics),
            status,
        )

    def run_synthetic_lab(
        ckpt_path: str,
        signal_type: str,
        noise_type: str,
        snr_db: float,
        duration_s: float,
    ):
        model, sr, meta = _get_model(ckpt_path)
        clean, noisy, info = create_noisy_sample(
            sr=sr,
            duration_s=duration_s,
            snr_db=snr_db,
            noise_type=noise_type,
            signal_type=signal_type,
        )
        denoised = denoise_waveform(model, noisy, device=device, sr=sr)
        metrics = compute_all_metrics(clean, denoised, sr=sr, noisy=noisy)
        wf_fig = create_waveform_figure(noisy, denoised, clean=clean, sr=sr, metrics=metrics)
        sp_fig = create_spectrogram_figure(noisy, denoised, clean=clean, sr=sr)
        status = (
            f"Generated {info['signal_type']} + {info['noise_type']} @ {info['snr_db']} dB | "
            f"Model: {meta.get('model_name')} | Device: {device}"
        )
        return (
            _to_int16_tuple(clean, sr),
            _to_int16_tuple(noisy, sr),
            _to_int16_tuple(denoised, sr),
            wf_fig,
            sp_fig,
            _format_metrics_rows(metrics),
            status,
        )

    ckpts = _discover_checkpoints(default_checkpoint)
    initial_ckpt = ckpts[0] if ckpts else (default_checkpoint or "denoiser_checkpoints/best.pt")

    with gr.Blocks(title="LLM-Denoiser Interactive Studio") as demo:
        gr.Markdown(
            "# LLM-Denoiser Interactive Studio\n"
            "Multi-scale **1D U-Net / Demucs-style** audio denoising with real-time "
            "waveform, spectrogram, and objective metric inspection."
        )
        with gr.Row():
            ckpt_box = gr.Dropdown(
                choices=ckpts or [initial_ckpt],
                value=initial_ckpt,
                allow_custom_value=True,
                label="Model Checkpoint (.pt / .pth)",
            )
            refresh_btn = gr.Button("Refresh Checkpoints", scale=0)
            status_md = gr.Markdown(f"Ready | Device: `{device}`")

        refresh_btn.click(
            fn=lambda: gr.update(choices=_discover_checkpoints(default_checkpoint) or [initial_ckpt]),
            outputs=ckpt_box,
        )

        with gr.Tabs():
            with gr.Tab("Denoise Audio"):
                with gr.Row():
                    in_noisy = gr.Audio(label="Noisy Audio (Upload or Record)", type="numpy")
                    in_clean = gr.Audio(label="Optional Clean Reference (for Metrics)", type="numpy")
                with gr.Row():
                    chunk_slider = gr.Slider(1.0, 10.0, value=4.0, step=0.5, label="Chunk Size (s)")
                    norm_check = gr.Checkbox(value=False, label="Peak Normalize Output")
                    run_btn = gr.Button("Denoise Audio", variant="primary")
                out_audio = gr.Audio(label="Denoised Output", type="numpy")
                out_metrics = gr.Dataframe(
                    headers=["Metric", "Value"],
                    datatype=["str", "str"],
                    label="Objective Metrics",
                )
                out_wf = gr.Plot(label="Waveform Comparison")
                out_sp = gr.Plot(label="Spectrogram Comparison & Removed Residual")

                run_btn.click(
                    fn=run_upload_denoise,
                    inputs=[ckpt_box, in_noisy, in_clean, chunk_slider, norm_check],
                    outputs=[out_audio, out_wf, out_sp, out_metrics, status_md],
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
                syn_metrics = gr.Dataframe(
                    headers=["Metric", "Value"],
                    datatype=["str", "str"],
                    label="Objective Metrics",
                )
                syn_wf = gr.Plot(label="Waveform Comparison")
                syn_sp = gr.Plot(label="Spectrogram Comparison & Removed Residual")

                gen_btn.click(
                    fn=run_synthetic_lab,
                    inputs=[ckpt_box, sig_dd, noise_dd, snr_sl, dur_sl],
                    outputs=[syn_clean, syn_noisy, syn_denoised, syn_wf, syn_sp, syn_metrics, status_md],
                )

    return demo


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch the Gradio web demo for LLM-Denoiser.")
    parser.add_argument("--checkpoint", default="denoiser_checkpoints/best.pt")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    demo = build_demo(default_checkpoint=args.checkpoint, device_pref=args.device)
    demo.launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
