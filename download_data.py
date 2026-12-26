"""Download, extract, and validate the Paddy Doctor dataset from Kaggle."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import zipfile
from pathlib import Path
from typing import Dict

from config import ExperimentConfig, get_config
from dataset import VALID_EXTENSIONS, resolve_images_root


RULES_URL = "https://www.kaggle.com/competitions/paddy-disease-classification/rules"


def check_kaggle_credentials() -> bool:
    """Return True if Kaggle API credentials are available via env or file."""
    if os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"):
        return True
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    if kaggle_json.is_file():
        return True
    config_dir = os.environ.get("KAGGLE_CONFIG_DIR")
    if config_dir and (Path(config_dir) / "kaggle.json").is_file():
        return True
    return False


def _find_extracted_root(cfg: ExperimentConfig) -> Path | None:
    """Return images root if all target classes already exist, else None."""
    try:
        return resolve_images_root(cfg.data_dir, cfg.class_names)
    except FileNotFoundError:
        return None


def validate_dataset(cfg: ExperimentConfig) -> Dict[str, int]:
    """Validate that all configured classes exist and return image counts."""
    images_root = resolve_images_root(cfg.data_dir, cfg.class_names)
    counts: Dict[str, int] = {}
    for cls_name in cfg.class_names:
        cls_dir = images_root / cls_name
        if not cls_dir.is_dir():
            raise FileNotFoundError(f"Folder kelas tidak ditemukan: {cls_dir}")
        n_images = sum(
            1
            for p in cls_dir.iterdir()
            if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS
        )
        if n_images == 0:
            raise ValueError(f"Tidak ada file citra di folder kelas: {cls_dir}")
        counts[cls_name] = n_images

    total = sum(counts.values())
    print(f"\n[VALIDASI] Root citra: {images_root}")
    for cls_name, count in counts.items():
        print(f"  - {cls_name:<24}: {count:>5} citra")
    print(f"  Total (5 kelas target)   : {total:>5} citra\n")
    return counts


def download_paddy_doctor(
    cfg: ExperimentConfig,
    force: bool = False,
    keep_zip: bool = False,
) -> Path:
    """Download and extract Paddy Doctor via Kaggle CLI."""
    cfg.data_dir.mkdir(parents=True, exist_ok=True)

    existing_root = _find_extracted_root(cfg)
    if existing_root is not None and not force:
        print(f"[SKIP] Dataset sudah tersedia di: {existing_root}")
        validate_dataset(cfg)
        return existing_root

    if force and cfg.data_dir.exists():
        print(f"[FORCE] Membersihkan direktori data: {cfg.data_dir}")
        shutil.rmtree(cfg.data_dir)
        cfg.data_dir.mkdir(parents=True, exist_ok=True)

    if not check_kaggle_credentials():
        raise RuntimeError(
            "Kredensial Kaggle tidak ditemukan. "
            "Upload kaggle.json ke ~/.kaggle/kaggle.json (chmod 600) atau set "
            "environment variable KAGGLE_USERNAME dan KAGGLE_KEY."
        )

    zip_path = cfg.data_dir / f"{cfg.kaggle_competition}.zip"
    if not zip_path.is_file() or force:
        cmd = [
            "kaggle",
            "competitions",
            "download",
            "-c",
            cfg.kaggle_competition,
            "-p",
            str(cfg.data_dir),
        ]
        print(f"[DOWNLOAD] Menjalankan: {' '.join(cmd)}")
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            err_msg = (result.stderr or result.stdout or "").strip()
            raise RuntimeError(
                f"Gagal mengunduh dataset Kaggle ({cfg.kaggle_competition}).\n"
                f"Detail: {err_msg}\n"
                "Pastikan Anda sudah login ke Kaggle dan menyetujui aturan kompetisi "
                f"(Accept Rules) di:\n  {RULES_URL}"
            )
        if not zip_path.is_file():
            # Fallback if Kaggle CLI saved under a different zip filename
            zip_candidates = sorted(cfg.data_dir.glob("*.zip"))
            if not zip_candidates:
                raise FileNotFoundError(
                    f"File zip tidak ditemukan setelah unduhan di {cfg.data_dir}"
                )
            zip_path = zip_candidates[0]

    print(f"[EXTRACT] Mengekstrak {zip_path.name} ke {cfg.data_dir} ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(cfg.data_dir)

    if not keep_zip and zip_path.is_file():
        zip_path.unlink()
        print(f"[CLEANUP] Menghapus arsip sementara: {zip_path.name}")

    images_root = resolve_images_root(cfg.data_dir, cfg.class_names)
    validate_dataset(cfg)
    return images_root


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Unduh & validasi dataset Paddy Doctor (5 kelas) dari Kaggle."
    )
    parser.add_argument("--data-dir", type=str, default=None, help="Folder tujuan dataset.")
    parser.add_argument("--output-dir", type=str, default=None, help="Folder output eksperimen.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Unduh ulang dan ekstrak ulang meskipun dataset sudah ada.",
    )
    parser.add_argument(
        "--keep-zip",
        action="store_true",
        help="Jangan hapus file zip setelah ekstraksi.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = get_config(data_dir=args.data_dir, output_dir=args.output_dir)
    download_paddy_doctor(cfg, force=args.force, keep_zip=args.keep_zip)


if __name__ == "__main__":
    main()
