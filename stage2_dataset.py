"""Stage 2 dataset builder: plug-and-play real CSV loader or transparent
agronomic disease-loss simulation paired with out-of-sample Stage 1 predictions.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

from config import ExperimentConfig, get_config


REQUIRED_REAL_COLUMNS = {
    "suhu",
    "curah_hujan",
    "kelembapan",
    "fase_tanam",
    "pred_label",
    "pred_prob",
    "s_inf",
    "yield_loss_pct",
}

DISEASE_VIRULENCE: Dict[str, float] = {
    "normal": 0.00,
    "brown_spot": 0.45,
    "bacterial_leaf_blight": 0.70,
    "blast": 0.85,
    "tungro": 0.90,
}

# Climate offsets reflecting mild ecological conditions favoring each pathogen
CLIMATE_SHIFTS: Dict[str, Dict[str, float]] = {
    "normal": {"suhu": 0.0, "curah_hujan": 0.0, "kelembapan": -3.0},
    "brown_spot": {"suhu": 1.0, "curah_hujan": -20.0, "kelembapan": 2.0},
    "bacterial_leaf_blight": {"suhu": 0.5, "curah_hujan": 35.0, "kelembapan": 5.5},
    "blast": {"suhu": -1.2, "curah_hujan": 30.0, "kelembapan": 6.5},
    "tungro": {"suhu": 1.5, "curah_hujan": 15.0, "kelembapan": 3.0},
}

GROWTH_STAGE_PROBS = (0.30, 0.30, 0.25, 0.15)
GROWTH_STAGE_MULTIPLIER: Dict[str, float] = {
    "vegetatif": 0.75,
    "generatif": 1.15,
    "pengisian_bulir": 1.25,
    "pematangan": 0.55,
}


def _simulate_agronomic_dataset(
    features_df: pd.DataFrame,
    cfg: ExperimentConfig,
) -> pd.DataFrame:
    """Generate realistic tropical paddy climate features and yield_loss_pct.

    Uses out-of-sample Stage 1 records (val + test). Ground-truth `true_label`
    is used strictly to simulate biological disease-loss response and is NEVER
    passed as an input feature to Stage 2 regression models.
    """
    rng = np.random.default_rng(cfg.seed)
    n = len(features_df)
    df = features_df.copy().reset_index(drop=True)

    fase_tanam = rng.choice(cfg.growth_stages, size=n, p=GROWTH_STAGE_PROBS)
    suhu_base = rng.normal(loc=27.5, scale=2.1, size=n)
    hujan_base = rng.normal(loc=190.0, scale=65.0, size=n)
    lembap_base = rng.normal(loc=78.0, scale=7.5, size=n)

    suhu = np.empty(n, dtype=np.float64)
    curah_hujan = np.empty(n, dtype=np.float64)
    kelembapan = np.empty(n, dtype=np.float64)
    yield_loss = np.empty(n, dtype=np.float64)

    noise = rng.normal(loc=0.0, scale=3.5, size=n)

    for i in range(n):
        true_lbl = str(df.at[i, "true_label"])
        s_inf = float(np.clip(df.at[i, "s_inf"], 0.0, 1.0))
        stage = str(fase_tanam[i])

        shift = CLIMATE_SHIFTS.get(true_lbl, {"suhu": 0.0, "curah_hujan": 0.0, "kelembapan": 0.0})
        t_val = float(np.clip(suhu_base[i] + shift["suhu"], 20.0, 36.0))
        r_val = float(np.clip(hujan_base[i] + shift["curah_hujan"], 15.0, 420.0))
        h_val = float(np.clip(lembap_base[i] + shift["kelembapan"], 50.0, 98.0))

        # Nonlinear abiotic environmental stress (baseline loss even without disease)
        temp_stress = 0.45 * ((t_val - 27.5) ** 2)
        rain_stress = (
            max(0.0, (100.0 - r_val) / 25.0) * 2.2
            + max(0.0, (r_val - 280.0) / 35.0) * 1.8
        )
        hum_stress = max(0.0, (h_val - 82.0) / 10.0) * 2.0
        env_loss = 2.0 + temp_stress + rain_stress + hum_stress

        # Agronomic disease-loss curve modulated by severity, stage, and humidity
        virulence = DISEASE_VIRULENCE.get(true_lbl, 0.5)
        stage_mult = GROWTH_STAGE_MULTIPLIER.get(stage, 1.0)
        hum_amp = 1.0 + 0.30 * ((h_val - 75.0) / 20.0)
        severity_term = s_inf ** 0.85
        disease_loss = (
            virulence
            * (18.0 + 48.0 * severity_term)
            * stage_mult
            * max(0.7, hum_amp)
        )

        total_loss = float(np.clip(env_loss + disease_loss + noise[i], 0.0, 95.0))

        suhu[i] = round(t_val, 2)
        curah_hujan[i] = round(r_val, 2)
        kelembapan[i] = round(h_val, 2)
        yield_loss[i] = round(total_loss, 3)

    df["suhu"] = suhu
    df["curah_hujan"] = curah_hujan
    df["kelembapan"] = kelembapan
    df["fase_tanam"] = fase_tanam
    df["yield_loss_pct"] = yield_loss
    return df


def build_stage2_dataset(cfg: ExperimentConfig) -> pd.DataFrame:
    """Load a real Stage 2 CSV if configured, otherwise build simulated dataset."""
    cfg.ensure_dirs()
    out_csv = cfg.stage2_dir / "stage2_dataset.csv"
    meta_path = cfg.stage2_dir / "stage2_simulation_metadata.json"

    if cfg.stage2_real_csv is not None:
        real_path = Path(cfg.stage2_real_csv)
        if not real_path.is_file():
            raise FileNotFoundError(
                f"File CSV data riil Tahap 2 tidak ditemukan: {real_path}"
            )
        df = pd.read_csv(real_path)
        missing = sorted(REQUIRED_REAL_COLUMNS - set(df.columns))
        if missing:
            raise ValueError(
                f"CSV Tahap 2 kurang kolom wajib: {missing}. "
                f"Kolom wajib: {sorted(REQUIRED_REAL_COLUMNS)}"
            )
        df.to_csv(out_csv, index=False)
        metadata = {
            "mode": "real_csv",
            "source_path": str(real_path),
            "num_samples": int(len(df)),
        }
        with meta_path.open("w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)
        print(f"[STAGE 2 DATA] Memuat data riil dari {real_path} ({len(df)} baris)")
        return df

    features_path = cfg.gradcam_dir / "stage1_gradcam_features.csv"
    if not features_path.is_file():
        raise FileNotFoundError(
            f"Fitur Grad-CAM Tahap 1 tidak ditemukan: {features_path}. "
            "Jalankan gradcam_utils.py terlebih dahulu."
        )

    features_df = pd.read_csv(features_path)
    sim_df = _simulate_agronomic_dataset(features_df, cfg)
    sim_df.to_csv(out_csv, index=False)

    metadata = {
        "mode": "agronomic_simulation",
        "source_features_csv": str(features_path),
        "source_splits": list(cfg.stage2_source_splits),
        "seed": int(cfg.seed),
        "num_samples": int(len(sim_df)),
        "target_column": "yield_loss_pct",
        "disease_virulence": DISEASE_VIRULENCE,
        "climate_shifts": CLIMATE_SHIFTS,
        "growth_stage_multiplier": GROWTH_STAGE_MULTIPLIER,
        "severity_exponent": 0.85,
        "gaussian_noise_sigma": 3.5,
        "note": (
            "Data lingkungan dan target yield_loss_pct disimulasikan berbasis kurva "
            "disease-loss agronomi dan dipasangkan dengan prediksi out-of-sample "
            "(val + test) Tahap 1. Kolom true_label tidak digunakan sebagai fitur model."
        ),
    }
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"[STAGE 2 DATA] Dataset simulasi agronomi disimpan ke: {out_csv} ({len(sim_df)} baris)")
    print(f"[STAGE 2 DATA] Metadata simulasi disimpan ke      : {meta_path}")
    print(
        f"  Statistik yield_loss_pct: mean={sim_df['yield_loss_pct'].mean():.2f}%, "
        f"std={sim_df['yield_loss_pct'].std():.2f}%, "
        f"min={sim_df['yield_loss_pct'].min():.2f}%, "
        f"max={sim_df['yield_loss_pct'].max():.2f}%"
    )
    return sim_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Bangun dataset Tahap 2 (mode simulasi disease-loss atau CSV riil)."
    )
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument(
        "--stage2-csv",
        type=str,
        default=None,
        help="Opsional: path ke CSV riil iklim + panen untuk menggantikan simulasi.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = get_config(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        stage2_real_csv=args.stage2_csv,
    )
    build_stage2_dataset(cfg)


if __name__ == "__main__":
    main()
