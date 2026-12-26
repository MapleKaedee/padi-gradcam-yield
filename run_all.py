"""End-to-end CLI orchestrator for the rice disease classification, Grad-CAM
severity extraction (Option B), and yield-loss regression ablation pipeline.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import List

from config import get_config, seed_everything
from download_data import download_paddy_doctor
from evaluate_stage1 import evaluate_all_stage1_models
from gradcam_utils import extract_gradcam_features, generate_gradcam_visualizations
from train_stage1 import train_all_stage1_models
from train_stage2 import run_stage2_experiments


ALL_STAGES = ("download", "train1", "eval1", "gradcam", "stage2")


def _print_artifact_summary(output_dir: Path) -> None:
    """Print key generated artifacts under output_dir."""
    print(f"\n{'=' * 70}")
    print(f"[RINGKASAN ARTEFAK] Folder output: {output_dir}")
    print(f"{'=' * 70}")
    if not output_dir.exists():
        print("  (Folder output belum memiliki file.)")
        return
    files = sorted(p for p in output_dir.rglob("*") if p.is_file())
    for fp in files:
        rel = fp.relative_to(output_dir).as_posix()
        size_kb = fp.stat().st_size / 1024.0
        print(f"  - {rel:<56} ({size_kb:>8.1f} KB)")
    print(f"Total file tersimpan: {len(files)}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Jalankan pipeline eksperimen terintegrasi secara end-to-end atau per tahap."
    )
    parser.add_argument("--data-dir", type=str, default=None, help="Direktori dataset Paddy Doctor.")
    parser.add_argument("--output-dir", type=str, default=None, help="Direktori output artefak.")
    parser.add_argument(
        "--stage2-csv",
        type=str,
        default=None,
        help="Opsional: path CSV data riil Tahap 2 (menggantikan simulasi agronomi).",
    )
    parser.add_argument(
        "--stages",
        nargs="+",
        default=["all"],
        choices=["all", *ALL_STAGES],
        help="Tahap yang dijalankan: all atau kombinasi dari download train1 eval1 gradcam stage2.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Daftar arsitektur Tahap 1 (default: mobilenetv3_large efficientnet_b0 resnet50).",
    )
    parser.add_argument(
        "--best-model",
        type=str,
        default=None,
        help="Override nama model terbaik untuk ekstraksi Grad-CAM.",
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Lewati tahap pengunduhan dataset Kaggle.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = get_config(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        stage2_real_csv=args.stage2_csv,
    )
    seed_everything(cfg.seed)

    requested: List[str] = list(ALL_STAGES) if "all" in args.stages else list(args.stages)
    if args.skip_download and "download" in requested:
        requested.remove("download")

    print("=" * 70)
    print("PIPELINE KLASIFIKASI PENYAKIT PADI, GRAD-CAM & PREDIKSI PANEN")
    print("=" * 70)
    print(f"Data dir   : {cfg.data_dir}")
    print(f"Output dir : {cfg.output_dir}")
    print(f"Tahapan    : {requested}")
    print(f"Kelas (5)  : {list(cfg.class_names)}")
    if cfg.stage2_real_csv is not None:
        print(f"Stage 2 CSV: {cfg.stage2_real_csv}")
    print("=" * 70)

    total_start = time.time()
    selected_best_model = args.best_model

    if "download" in requested:
        t0 = time.time()
        download_paddy_doctor(cfg)
        print(f"[TIMING] download selesai dalam {time.time() - t0:.1f} detik.")

    if "train1" in requested:
        t0 = time.time()
        train_all_stage1_models(cfg, model_names=args.models)
        print(f"[TIMING] train1 selesai dalam {(time.time() - t0) / 60:.2f} menit.")

    if "eval1" in requested:
        t0 = time.time()
        _, auto_best_model = evaluate_all_stage1_models(cfg, model_names=args.models)
        if selected_best_model is None:
            selected_best_model = auto_best_model
        print(f"[TIMING] eval1 selesai dalam {time.time() - t0:.1f} detik.")

    if "gradcam" in requested:
        t0 = time.time()
        features_df = extract_gradcam_features(cfg, model_name=selected_best_model)
        generate_gradcam_visualizations(cfg, features_df, model_name=selected_best_model)
        print(f"[TIMING] gradcam selesai dalam {time.time() - t0:.1f} detik.")

    if "stage2" in requested:
        t0 = time.time()
        run_stage2_experiments(cfg)
        print(f"[TIMING] stage2 selesai dalam {time.time() - t0:.1f} detik.")

    print(f"\n[SELESAI] Total waktu eksekusi: {(time.time() - total_start) / 60:.2f} menit.")
    _print_artifact_summary(cfg.output_dir)


if __name__ == "__main__":
    main()
