"""Prepare the VoiceBank+DEMAND speech denoising dataset for LLM-Denoiser.

Expected layout of `--raw-dir` (extracted from the official Edinburgh DataShare
archives or matching mirrors):

    <raw_dir>/
      clean_trainset_28spk_wav/   (or clean_trainset_56spk_wav/)
      noisy_trainset_28spk_wav/   (or noisy_trainset_56spk_wav/)
      clean_testset_wav/
      noisy_testset_wav/

This script matches filenames across clean/noisy splits, resamples audio from
48 kHz to `--target-sr` (default 16000 Hz) as mono float32 WAV, writes:

    <output_dir>/
      train/{clean,noisy}/*.wav
      test/{clean,noisy}/*.wav
      manifest.csv

Optionally pass `--download-info` to print the official download page and
directory layout instructions.
"""

import argparse
import csv
import shutil
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from tqdm import tqdm

from utils import ensure_dir, load_audio, save_audio

AUDIO_EXTS = {".wav", ".flac", ".ogg"}

OFFICIAL_DATASHARE_URL = "https://datashare.ed.ac.uk/handle/10283/2791"

EXPECTED_SPLITS: List[Tuple[str, List[str], List[str]]] = [
    (
        "train",
        ["clean_trainset_28spk_wav", "clean_trainset_56spk_wav"],
        ["noisy_trainset_28spk_wav", "noisy_trainset_56spk_wav"],
    ),
    (
        "test",
        ["clean_testset_wav"],
        ["noisy_testset_wav"],
    ),
]


def _find_subdir(root: Path, candidates: List[str]) -> Optional[Path]:
    for name in candidates:
        p = root / name
        if p.is_dir():
            return p
        # Handle archives wrapped inside one extra nested folder
        matches = [m for m in root.rglob(name) if m.is_dir()]
        if matches:
            return matches[0]
    return None


def extract_archives(raw_dir: Path) -> None:
    """Extract any .zip archives found directly under raw_dir."""
    zips = sorted(raw_dir.glob("*.zip"))
    for zpath in zips:
        print(f"Extracting '{zpath.name}'...")
        with zipfile.ZipFile(zpath, "r") as zf:
            zf.extractall(raw_dir)


def prepare_split(
    split_name: str,
    clean_src: Path,
    noisy_src: Path,
    output_dir: Path,
    target_sr: int = 16000,
    max_files: Optional[int] = None,
    copy_if_same_sr: bool = False,
) -> List[Dict[str, str]]:
    """Match, optionally resample, and write clean/noisy pairs for one split."""
    clean_map = {p.name: p for p in clean_src.iterdir() if p.is_file() and p.suffix.lower() in AUDIO_EXTS}
    noisy_map = {p.name: p for p in noisy_src.iterdir() if p.is_file() and p.suffix.lower() in AUDIO_EXTS}
    shared = sorted(set(clean_map) & set(noisy_map))
    if not shared:
        raise ValueError(f"No matching filenames found between '{clean_src}' and '{noisy_src}'.")
    if max_files is not None and max_files > 0:
        shared = shared[:max_files]

    clean_out = ensure_dir(output_dir / split_name / "clean")
    noisy_out = ensure_dir(output_dir / split_name / "noisy")
    manifest_rows: List[Dict[str, str]] = []

    for name in tqdm(shared, desc=f"Preparing {split_name}", unit="file"):
        c_src = clean_map[name]
        n_src = noisy_map[name]
        c_dst = clean_out / Path(name).with_suffix(".wav").name
        n_dst = noisy_out / Path(name).with_suffix(".wav").name

        if copy_if_same_sr:
            import soundfile as sf

            c_info = sf.info(str(c_src))
            n_info = sf.info(str(n_src))
            if c_info.samplerate == target_sr and n_info.samplerate == target_sr and c_info.channels == 1 and n_info.channels == 1:
                shutil.copy2(c_src, c_dst)
                shutil.copy2(n_src, n_dst)
                duration_s = c_info.duration
            else:
                c_audio, _ = load_audio(c_src, target_sr=target_sr, mono=True)
                n_audio, _ = load_audio(n_src, target_sr=target_sr, mono=True)
                min_len = min(len(c_audio), len(n_audio))
                save_audio(c_dst, c_audio[:min_len], sr=target_sr)
                save_audio(n_dst, n_audio[:min_len], sr=target_sr)
                duration_s = min_len / float(target_sr)
        else:
            c_audio, _ = load_audio(c_src, target_sr=target_sr, mono=True)
            n_audio, _ = load_audio(n_src, target_sr=target_sr, mono=True)
            min_len = min(len(c_audio), len(n_audio))
            save_audio(c_dst, c_audio[:min_len], sr=target_sr)
            save_audio(n_dst, n_audio[:min_len], sr=target_sr)
            duration_s = min_len / float(target_sr)

        manifest_rows.append(
            {
                "split": split_name,
                "filename": c_dst.name,
                "sr": str(target_sr),
                "duration_s": f"{duration_s:.3f}",
            }
        )

    return manifest_rows


def prepare_voicebank_demand(
    raw_dir: Path,
    output_dir: Path,
    target_sr: int = 16000,
    max_train: Optional[int] = None,
    max_test: Optional[int] = None,
    extract_zips: bool = False,
) -> Path:
    """Prepare train/test VoiceBank+DEMAND splits into clean/noisy folders."""
    raw_dir = Path(raw_dir)
    output_dir = Path(output_dir)
    if not raw_dir.exists():
        raise FileNotFoundError(
            f"Raw dataset directory '{raw_dir}' does not exist.\n"
            f"Download VoiceBank+DEMAND from: {OFFICIAL_DATASHARE_URL}"
        )

    if extract_zips:
        extract_archives(raw_dir)

    all_rows: List[Dict[str, str]] = []
    found_any = False
    for split_name, clean_cands, noisy_cands in EXPECTED_SPLITS:
        c_dir = _find_subdir(raw_dir, clean_cands)
        n_dir = _find_subdir(raw_dir, noisy_cands)
        if c_dir is None or n_dir is None:
            print(f"Skipping '{split_name}' (could not find matching folders {clean_cands} / {noisy_cands}).")
            continue
        found_any = True
        limit = max_train if split_name == "train" else max_test
        rows = prepare_split(
            split_name=split_name,
            clean_src=c_dir,
            noisy_src=n_dir,
            output_dir=output_dir,
            target_sr=target_sr,
            max_files=limit,
            copy_if_same_sr=True,
        )
        all_rows.extend(rows)

    if not found_any:
        raise FileNotFoundError(
            f"No VoiceBank+DEMAND folders found under '{raw_dir}'. "
            f"Run with --download-info for expected directory layout."
        )

    ensure_dir(output_dir)
    manifest_path = output_dir / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["split", "filename", "sr", "duration_s"])
        writer.writeheader()
        writer.writerows(all_rows)

    print(f"Prepared {len(all_rows)} VoiceBank+DEMAND pairs in '{output_dir}' (manifest: '{manifest_path}').")
    return output_dir


def print_download_info() -> None:
    print(
        f"""VoiceBank+DEMAND Setup Guide
============================
Official dataset page:
  {OFFICIAL_DATASHARE_URL}

Download the 4 archives into a folder (e.g. ./raw_vbd/):
  - clean_trainset_28spk_wav.zip
  - noisy_trainset_28spk_wav.zip
  - clean_testset_wav.zip
  - noisy_testset_wav.zip

Then extract & resample to 16 kHz:
  python prepare_voicebank.py --raw-dir raw_vbd --output-dir vbd_16k --extract-zips --target-sr 16000

Then train on the real speech dataset (with held-out test set validation):
  python train.py \\
    --data-dir vbd_16k/train \\
    --val-dir vbd_16k/test \\
    --save-dir vbd_checkpoints \\
    --model demucs_unet \\
    --epochs 40 \\
    --batch-size 16 \\
    --lr 3e-4 \\
    --amp
"""
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare VoiceBank+DEMAND dataset for LLM-Denoiser.")
    parser.add_argument("--raw-dir", default="raw_vbd", help="Directory with extracted folders or .zip archives.")
    parser.add_argument("--output-dir", default="vbd_16k", help="Destination directory for train/ and test/ pairs.")
    parser.add_argument("--target-sr", type=int, default=16000)
    parser.add_argument("--max-train", type=int, default=None, help="Optional cap on training pairs.")
    parser.add_argument("--max-test", type=int, default=None, help="Optional cap on test pairs.")
    parser.add_argument("--extract-zips", action="store_true", help="Extract .zip files in --raw-dir first.")
    parser.add_argument("--download-info", action="store_true", help="Print official download and usage steps.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.download_info:
        print_download_info()
        return
    prepare_voicebank_demand(
        raw_dir=Path(args.raw_dir),
        output_dir=Path(args.output_dir),
        target_sr=args.target_sr,
        max_train=args.max_train,
        max_test=args.max_test,
        extract_zips=args.extract_zips,
    )


if __name__ == "__main__":
    main()
