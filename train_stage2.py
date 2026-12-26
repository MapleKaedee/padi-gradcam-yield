"""Stage 2 yield-loss regression and ablation study (5-fold CV) comparing
XGBoost Regressor and PyTorch TabularMLP on Scenario A vs Scenario B.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch.utils.data import DataLoader, TensorDataset
from xgboost import XGBRegressor

from config import ExperimentConfig, get_config, get_device, seed_everything
from stage2_dataset import build_stage2_dataset


class TabularMLP(nn.Module):
    """Feed-forward MLP regressor with BatchNorm, ReLU, and Dropout."""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: Sequence[int] = (64, 32),
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        layers: List[nn.Module] = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            layers.extend(
                [
                    nn.Linear(prev_dim, h_dim),
                    nn.BatchNorm1d(h_dim),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                ]
            )
            prev_dim = h_dim
        layers.append(nn.Linear(prev_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def _get_feature_columns(
    scenario: str,
    cfg: ExperimentConfig,
    df: pd.DataFrame,
) -> Tuple[List[str], List[str]]:
    """Return (numeric_cols, categorical_cols) for Scenario A or Scenario B."""
    base_num = ["suhu", "curah_hujan", "kelembapan"]
    base_cat = ["fase_tanam"]

    if scenario == "A":
        return base_num, base_cat
    if scenario == "B":
        prob_cols = [f"prob_{c}" for c in cfg.class_names if f"prob_{c}" in df.columns]
        num_cols = base_num + ["pred_prob", "s_inf"] + prob_cols
        cat_cols = base_cat + ["pred_label"]
        return num_cols, cat_cols

    raise ValueError(f"Skenario tidak dikenal: '{scenario}'. Gunakan 'A' atau 'B'.")


def build_preprocessor(
    scenario: str,
    cfg: ExperimentConfig,
    df: pd.DataFrame,
) -> ColumnTransformer:
    """Create an unfitted ColumnTransformer (StandardScaler + OneHotEncoder)."""
    num_cols, cat_cols = _get_feature_columns(scenario, cfg, df)
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ],
        remainder="drop",
    )


def _get_transformed_feature_names(preprocessor: ColumnTransformer) -> List[str]:
    names = list(preprocessor.get_feature_names_out())
    cleaned = [n.replace("num__", "").replace("cat__", "") for n in names]
    return cleaned


def train_predict_mlp_fold(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    cfg: ExperimentConfig,
    device: torch.device,
    fold_seed: int,
) -> np.ndarray:
    """Train TabularMLP with internal train/es split (no leakage into outer val fold)."""
    seed_everything(fold_seed)

    X_sub_tr, X_sub_es, y_sub_tr, y_sub_es = train_test_split(
        X_train,
        y_train,
        test_size=0.15,
        random_state=fold_seed,
    )

    tr_ds = TensorDataset(
        torch.tensor(X_sub_tr, dtype=torch.float32),
        torch.tensor(y_sub_tr, dtype=torch.float32),
    )
    # Prevent BatchNorm1d error when the final mini-batch would have size 1
    drop_last = len(tr_ds) > cfg.mlp_batch_size
    tr_loader = DataLoader(
        tr_ds,
        batch_size=min(cfg.mlp_batch_size, len(tr_ds)),
        shuffle=True,
        drop_last=drop_last,
    )

    X_es_t = torch.tensor(X_sub_es, dtype=torch.float32, device=device)
    y_es_t = torch.tensor(y_sub_es, dtype=torch.float32, device=device)
    X_val_t = torch.tensor(X_val, dtype=torch.float32, device=device)

    model = TabularMLP(
        input_dim=X_train.shape[1],
        hidden_dims=cfg.mlp_hidden_dims,
        dropout=cfg.mlp_dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.mlp_lr,
        weight_decay=cfg.mlp_weight_decay,
    )
    criterion = nn.MSELoss()

    best_es_loss = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    patience_counter = 0

    for _epoch in range(cfg.mlp_epochs):
        model.train()
        for bx, by in tr_loader:
            bx = bx.to(device)
            by = by.to(device)
            optimizer.zero_grad(set_to_none=True)
            preds = model(bx)
            loss = criterion(preds, by)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.inference_mode():
            es_preds = model(X_es_t)
            es_loss = float(criterion(es_preds, y_es_t).item())

        if es_loss < best_es_loss - 1e-5:
            best_es_loss = es_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= cfg.mlp_patience:
                break

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    with torch.inference_mode():
        val_preds = model(X_val_t).cpu().numpy()
    return np.clip(val_preds, 0.0, 100.0)


def train_predict_xgb_fold(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    cfg: ExperimentConfig,
    fold_seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Train XGBRegressor on one CV fold and return (predictions, feature_importances)."""
    params = dict(cfg.xgb_params)
    params["random_state"] = fold_seed
    model = XGBRegressor(**params)
    model.fit(X_train, y_train, verbose=False)
    preds = np.clip(model.predict(X_val), 0.0, 100.0)
    return preds.astype(np.float64), model.feature_importances_.astype(np.float64)


def _plot_ablation_comparison(summary_df: pd.DataFrame, cfg: ExperimentConfig) -> Path:
    """Plot RMSE, MAE, and R² side-by-side for Scenario A vs Scenario B."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))
    metrics = [
        ("rmse_mean", "rmse_std", "RMSE (persentase poin)", True),
        ("mae_mean", "mae_std", "MAE (persentase poin)", True),
        ("r2_mean", "r2_std", "R² Score", False),
    ]
    models = ["XGBoost", "MLP"]
    x = np.arange(len(models))
    width = 0.34

    for ax, (m_col, s_col, ylabel, lower_better) in zip(axes, metrics):
        scen_a = [
            summary_df.loc[(summary_df["scenario"] == "A") & (summary_df["model"] == m), m_col].iloc[0]
            for m in models
        ]
        scen_a_err = [
            summary_df.loc[(summary_df["scenario"] == "A") & (summary_df["model"] == m), s_col].iloc[0]
            for m in models
        ]
        scen_b = [
            summary_df.loc[(summary_df["scenario"] == "B") & (summary_df["model"] == m), m_col].iloc[0]
            for m in models
        ]
        scen_b_err = [
            summary_df.loc[(summary_df["scenario"] == "B") & (summary_df["model"] == m), s_col].iloc[0]
            for m in models
        ]

        b1 = ax.bar(
            x - width / 2,
            scen_a,
            width,
            yerr=scen_a_err,
            capsize=4,
            label="Skenario A (Lingkungan)",
            color="#8C96A0",
        )
        b2 = ax.bar(
            x + width / 2,
            scen_b,
            width,
            yerr=scen_b_err,
            capsize=4,
            label="Skenario B (+ Grad-CAM)",
            color="#2B83BA",
        )
        ax.set_xticks(x)
        ax.set_xticklabels(models)
        ax.set_ylabel(ylabel)
        suffix = " (lebih rendah lebih baik)" if lower_better else " (lebih tinggi lebih baik)"
        ax.set_title(f"{ylabel.split(' (')[0]}\n{suffix}", fontsize=10.5)
        ax.grid(axis="y", alpha=0.3)

        ymax = max(
            max(np.array(scen_a) + np.array(scen_a_err)),
            max(np.array(scen_b) + np.array(scen_b_err)),
        )
        ax.set_ylim(0, max(ymax * 1.28, 1.0))
        for bar in list(b1) + list(b2):
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + ymax * 0.04,
                f"{h:.2f}",
                ha="center",
                fontsize=8.5,
            )

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.05))
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])

    out_path = cfg.stage2_dir / "stage2_ablation_comparison.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_pred_vs_actual(
    y_true: np.ndarray,
    oof_preds: Dict[Tuple[str, str], np.ndarray],
    summary_df: pd.DataFrame,
    cfg: ExperimentConfig,
) -> Path:
    """Plot 2x2 out-of-fold predicted vs actual yield loss scatter grid."""
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 9.5))
    layout = [
        ("A", "XGBoost", "Skenario A (Lingkungan) - XGBoost"),
        ("A", "MLP", "Skenario A (Lingkungan) - MLP"),
        ("B", "XGBoost", "Skenario B (+ Grad-CAM) - XGBoost"),
        ("B", "MLP", "Skenario B (+ Grad-CAM) - MLP"),
    ]
    lo = 0.0
    hi = float(max(y_true.max(), max(p.max() for p in oof_preds.values())) * 1.05)

    for ax, (scen, model, title) in zip(axes.flat, layout):
        y_pred = oof_preds[(scen, model)]
        row = summary_df[(summary_df["scenario"] == scen) & (summary_df["model"] == model)].iloc[0]
        ax.scatter(y_true, y_pred, s=14, alpha=0.45, color=("#7F8C8D" if scen == "A" else "#1F78B4"))
        ax.plot([lo, hi], [lo, hi], "r--", linewidth=1.5, label="Ideal (y = ŷ)")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_xlabel("Aktual Yield Loss (%)")
        ax.set_ylabel("Prediksi Yield Loss (%)")
        ax.set_title(f"{title}\nRMSE={row['rmse_mean']:.2f}, R²={row['r2_mean']:.3f}", fontsize=10.5)
        ax.legend(loc="upper left", fontsize=8.5)
        ax.grid(alpha=0.3)

    plt.tight_layout()
    out_path = cfg.stage2_dir / "stage2_pred_vs_actual.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_xgb_feature_importance(
    feature_names: Sequence[str],
    importances: np.ndarray,
    cfg: ExperimentConfig,
) -> Path:
    """Plot top-15 mean feature importances for XGBoost Scenario B across CV folds."""
    imp_df = (
        pd.DataFrame({"feature": feature_names, "importance": importances})
        .sort_values("importance", ascending=False)
        .head(15)
        .sort_values("importance", ascending=True)
    )
    fig, ax = plt.subplots(figsize=(9.2, 5.8))
    ax.barh(imp_df["feature"], imp_df["importance"], color="#2B83BA")
    ax.set_xlabel("Rata-rata Feature Importance (Gain)")
    ax.set_title("Top-15 Fitur Paling Berpengaruh — XGBoost Skenario B (5-Fold CV)")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()

    out_path = cfg.stage2_dir / "xgboost_feature_importance_skenario_b.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _export_table_4_3(summary_df: pd.DataFrame, cfg: ExperimentConfig) -> Tuple[Path, Path]:
    """Export Table 4.3 ablation results to CSV and ready-to-paste Markdown."""
    csv_path = cfg.tables_dir / "tabel_4_3_uji_ablasi.csv"
    md_path = cfg.tables_dir / "tabel_4_3_uji_ablasi.md"
    summary_df.to_csv(csv_path, index=False)

    lines = [
        "# Tabel 4.3 Evaluasi Prediksi Kehilangan Hasil Panen dan Uji Ablasi (Tahap 2)",
        "",
        f"Evaluasi menggunakan **{cfg.cv_folds}-fold cross-validation** (nilai rata-rata ± simpangan baku).",
        "",
        "| Skenario Fitur | Model Regresi | MAE | RMSE | R² |",
        "| :--- | :--- | ---: | ---: | ---: |",
    ]
    for _, row in summary_df.iterrows():
        lines.append(
            f"| {row['scenario_label']} | {row['model']} | "
            f"{row['mae_mean']:.2f} ± {row['mae_std']:.2f} | "
            f"{row['rmse_mean']:.2f} ± {row['rmse_std']:.2f} | "
            f"{row['r2_mean']:.3f} ± {row['r2_std']:.3f} |"
        )

    lines.append("")
    lines.append("### Ringkasan Penurunan Error (Skenario A → Skenario B)")
    for model_name in ("XGBoost", "MLP"):
        row_a = summary_df[(summary_df["scenario"] == "A") & (summary_df["model"] == model_name)].iloc[0]
        row_b = summary_df[(summary_df["scenario"] == "B") & (summary_df["model"] == model_name)].iloc[0]
        rmse_drop_pct = (row_a["rmse_mean"] - row_b["rmse_mean"]) / max(row_a["rmse_mean"], 1e-8) * 100.0
        mae_drop_pct = (row_a["mae_mean"] - row_b["mae_mean"]) / max(row_a["mae_mean"], 1e-8) * 100.0
        lines.append(
            f"- **{model_name}:** RMSE {row_a['rmse_mean']:.2f} → {row_b['rmse_mean']:.2f} "
            f"({rmse_drop_pct:+.1f}%), MAE {row_a['mae_mean']:.2f} → {row_b['mae_mean']:.2f} "
            f"({mae_drop_pct:+.1f}%), R² {row_a['r2_mean']:.3f} → {row_b['r2_mean']:.3f}"
        )

    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n[TABEL 4.3] CSV     : {csv_path}")
    print(f"[TABEL 4.3] Markdown: {md_path}")
    return csv_path, md_path


def run_stage2_experiments(cfg: ExperimentConfig) -> pd.DataFrame:
    """Build Stage 2 dataset and execute 5-fold CV ablation for XGBoost and MLP."""
    cfg.ensure_dirs()
    seed_everything(cfg.seed)
    device = get_device()

    df = build_stage2_dataset(cfg)
    y = df["yield_loss_pct"].to_numpy(dtype=np.float64)

    kf = KFold(n_splits=cfg.cv_folds, shuffle=True, random_state=cfg.seed)
    scenario_labels = {
        "A": "Skenario A (Lingkungan saja)",
        "B": "Skenario B (Terintegrasi + Grad-CAM)",
    }

    fold_records: List[Dict[str, object]] = []
    oof_preds: Dict[Tuple[str, str], np.ndarray] = {}
    xgb_b_importances: List[np.ndarray] = []
    xgb_b_feature_names: List[str] = []

    print(f"\n[STAGE 2 CV] {cfg.cv_folds}-Fold Cross-Validation | Sampel: {len(df)} | Device MLP: {device}")

    for scenario in ("A", "B"):
        num_cols, cat_cols = _get_feature_columns(scenario, cfg, df)
        X_raw = df[num_cols + cat_cols].copy()

        oof_xgb = np.zeros(len(df), dtype=np.float64)
        oof_mlp = np.zeros(len(df), dtype=np.float64)

        for fold_idx, (tr_idx, va_idx) in enumerate(kf.split(X_raw), start=1):
            fold_seed = cfg.seed + fold_idx * 101
            preprocessor = build_preprocessor(scenario, cfg, df)
            X_tr = preprocessor.fit_transform(X_raw.iloc[tr_idx]).astype(np.float32)
            X_va = preprocessor.transform(X_raw.iloc[va_idx]).astype(np.float32)
            y_tr, y_va = y[tr_idx], y[va_idx]

            # XGBoost
            pred_xgb, imp_xgb = train_predict_xgb_fold(X_tr, y_tr, X_va, cfg, fold_seed)
            oof_xgb[va_idx] = pred_xgb
            fold_records.append(
                {
                    "scenario": scenario,
                    "scenario_label": scenario_labels[scenario],
                    "model": "XGBoost",
                    "fold": fold_idx,
                    "mae": float(mean_absolute_error(y_va, pred_xgb)),
                    "rmse": float(np.sqrt(mean_squared_error(y_va, pred_xgb))),
                    "r2": float(r2_score(y_va, pred_xgb)),
                }
            )
            if scenario == "B":
                xgb_b_importances.append(imp_xgb)
                if not xgb_b_feature_names:
                    xgb_b_feature_names = _get_transformed_feature_names(preprocessor)

            # PyTorch TabularMLP
            pred_mlp = train_predict_mlp_fold(X_tr, y_tr, X_va, cfg, device, fold_seed)
            oof_mlp[va_idx] = pred_mlp
            fold_records.append(
                {
                    "scenario": scenario,
                    "scenario_label": scenario_labels[scenario],
                    "model": "MLP",
                    "fold": fold_idx,
                    "mae": float(mean_absolute_error(y_va, pred_mlp)),
                    "rmse": float(np.sqrt(mean_squared_error(y_va, pred_mlp))),
                    "r2": float(r2_score(y_va, pred_mlp)),
                }
            )

        oof_preds[(scenario, "XGBoost")] = oof_xgb
        oof_preds[(scenario, "MLP")] = oof_mlp

    fold_df = pd.DataFrame(fold_records)
    fold_csv = cfg.stage2_dir / "stage2_cv_fold_metrics.csv"
    fold_df.to_csv(fold_csv, index=False)

    summary_rows: List[Dict[str, object]] = []
    for scenario in ("A", "B"):
        for model_name in ("XGBoost", "MLP"):
            sub = fold_df[(fold_df["scenario"] == scenario) & (fold_df["model"] == model_name)]
            summary_rows.append(
                {
                    "scenario": scenario,
                    "scenario_label": scenario_labels[scenario],
                    "model": model_name,
                    "mae_mean": float(sub["mae"].mean()),
                    "mae_std": float(sub["mae"].std(ddof=1)),
                    "rmse_mean": float(sub["rmse"].mean()),
                    "rmse_std": float(sub["rmse"].std(ddof=1)),
                    "r2_mean": float(sub["r2"].mean()),
                    "r2_std": float(sub["r2"].std(ddof=1)),
                }
            )
    summary_df = pd.DataFrame(summary_rows)

    print("\n[RINGKASAN UJI ABLASI TAHAP 2]")
    print(summary_df[["scenario_label", "model", "mae_mean", "rmse_mean", "r2_mean"]].to_string(index=False))

    _export_table_4_3(summary_df, cfg)
    ablation_plot = _plot_ablation_comparison(summary_df, cfg)
    scatter_plot = _plot_pred_vs_actual(y, oof_preds, summary_df, cfg)
    print(f"[VISUAL] Grafik uji ablasi          : {ablation_plot}")
    print(f"[VISUAL] Grafik prediksi vs aktual  : {scatter_plot}")

    if xgb_b_importances and xgb_b_feature_names:
        mean_imp = np.mean(np.stack(xgb_b_importances, axis=0), axis=0)
        imp_plot = _plot_xgb_feature_importance(xgb_b_feature_names, mean_imp, cfg)
        print(f"[VISUAL] Feature importance XGBoost : {imp_plot}")

    return summary_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Latih & evaluasi model regresi Tahap 2 (XGBoost & PyTorch MLP) dengan 5-fold CV."
    )
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument(
        "--stage2-csv",
        type=str,
        default=None,
        help="Opsional: path ke CSV riil iklim + panen.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = get_config(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        stage2_real_csv=args.stage2_csv,
    )
    run_stage2_experiments(cfg)


if __name__ == "__main__":
    main()
