"""Stage 1 evaluation script: test-set classification metrics, confusion matrices,
parameter counts, CUDA-synchronized batch-size-1 inference latency, and Table 4.1 export.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import ExperimentConfig, get_config, get_device, seed_everything
from dataset import build_dataloaders, create_or_load_splits
from models import count_parameters, load_trained_model


@torch.inference_mode()
def benchmark_inference_ms(
    model: nn.Module,
    device: torch.device,
    image_size: int = 224,
    warmup: int = 30,
    runs: int = 200,
) -> float:
    """Measure average single-image (batch_size=1) inference latency in milliseconds."""
    model.eval()
    dummy_input = torch.randn(1, 3, image_size, image_size, device=device)

    for _ in range(warmup):
        _ = model(dummy_input)
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    start = time.perf_counter()
    for _ in range(runs):
        _ = model(dummy_input)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed_s = time.perf_counter() - start
    return float((elapsed_s / runs) * 1000.0)


def plot_confusion_matrix(
    cm: np.ndarray,
    model_name: str,
    cfg: ExperimentConfig,
) -> Path:
    """Plot and save a 300-dpi confusion matrix (counts and row-normalized %)."""
    display_model = cfg.model_display_names.get(model_name, model_name)
    labels = [cfg.display_names.get(c, c) for c in cfg.class_names]

    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0) * 100.0

    annot = np.empty_like(cm, dtype=object)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            annot[i, j] = f"{cm[i, j]}\n({cm_norm[i, j]:.1f}%)"

    fig, ax = plt.subplots(figsize=(8.2, 6.8))
    sns.heatmap(
        cm_norm,
        annot=annot,
        fmt="",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        vmin=0.0,
        vmax=100.0,
        cbar_kws={"label": "Persentase per Kelas Aktual (%)"},
        ax=ax,
    )
    ax.set_title(f"Confusion Matrix - {display_model} (Test Set)", fontsize=13, pad=12)
    ax.set_xlabel("Kelas Prediksi", fontsize=11)
    ax.set_ylabel("Kelas Aktual", fontsize=11)
    plt.xticks(rotation=25, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()

    out_path = cfg.stage1_dir / f"{model_name}_confusion_matrix.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_stage1_comparison(
    results_df: pd.DataFrame,
    cfg: ExperimentConfig,
) -> Path:
    """Plot side-by-side Accuracy, Macro F1, and inference latency comparison."""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))

    x = np.arange(len(results_df))
    width = 0.36
    model_labels = results_df["display_name"].tolist()

    b1 = axes[0].bar(x - width / 2, results_df["accuracy_pct"], width, label="Accuracy (%)")
    b2 = axes[0].bar(x + width / 2, results_df["macro_f1_pct"], width, label="Macro F1 (%)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(model_labels, rotation=15, ha="right")
    axes[0].set_ylim(0, 108)
    axes[0].set_ylabel("Skor (%)")
    axes[0].set_title("Perbandingan Akurasi & Macro F1 (Test Set)")
    axes[0].legend(loc="lower right")
    axes[0].grid(axis="y", alpha=0.3)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.2f}", ha="center", fontsize=8.5)

    b3 = axes[1].bar(x, results_df["inference_ms"], width=0.5, color="#4C72B0")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(model_labels, rotation=15, ha="right")
    axes[1].set_ylabel("Waktu Inferensi (ms/citra)")
    axes[1].set_title("Kecepatan Inferensi (Batch Size = 1)")
    axes[1].grid(axis="y", alpha=0.3)
    ymax = max(results_df["inference_ms"].max() * 1.25, 1.0)
    axes[1].set_ylim(0, ymax)
    for bar in b3:
        h = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width() / 2, h + ymax * 0.02, f"{h:.2f}", ha="center", fontsize=9)

    plt.tight_layout()
    out_path = cfg.stage1_dir / "stage1_model_comparison.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def evaluate_single_model(
    cfg: ExperimentConfig,
    model_name: str,
    test_loader: DataLoader,
    device: torch.device,
) -> Dict[str, object]:
    """Evaluate one trained Stage 1 model on the held-out test set."""
    display = cfg.model_display_names.get(model_name, model_name)
    print(f"\n[EVALUASI] {display} ({model_name}) ...")

    model = load_trained_model(cfg, model_name, device)
    param_info = count_parameters(model)

    all_preds: List[np.ndarray] = []
    all_targets: List[np.ndarray] = []
    all_probs: List[np.ndarray] = []
    all_paths: List[str] = []

    amp_enabled = cfg.use_amp and device.type == "cuda"
    with torch.inference_mode():
        for batch in tqdm(test_loader, desc=f"  Test {model_name}", leave=False):
            if len(batch) == 3:
                images, targets, paths = batch
                all_paths.extend(list(paths))
            else:
                images, targets = batch

            images = images.to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                logits = model(images)
                probs = F.softmax(logits.float(), dim=1)

            preds = torch.argmax(probs, dim=1)
            all_preds.append(preds.cpu().numpy())
            all_targets.append(targets.numpy())
            all_probs.append(probs.cpu().numpy())

    y_true = np.concatenate(all_targets)
    y_pred = np.concatenate(all_preds)
    probs_arr = np.concatenate(all_probs, axis=0)

    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    rec = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(cfg.class_names))))
    cm_path = plot_confusion_matrix(cm, model_name, cfg)

    report_dict = classification_report(
        y_true,
        y_pred,
        target_names=list(cfg.class_names),
        output_dict=True,
        zero_division=0,
    )
    report_path = cfg.stage1_dir / f"{model_name}_classification_report.json"
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report_dict, f, indent=2)

    pred_df = pd.DataFrame(
        {
            "rel_path": all_paths if all_paths else np.arange(len(y_true)),
            "true_idx": y_true,
            "true_label": [cfg.class_names[i] for i in y_true],
            "pred_idx": y_pred,
            "pred_label": [cfg.class_names[i] for i in y_pred],
            "pred_prob": probs_arr[np.arange(len(y_pred)), y_pred],
            "is_correct": (y_true == y_pred),
        }
    )
    for idx, cls_name in enumerate(cfg.class_names):
        pred_df[f"prob_{cls_name}"] = probs_arr[:, idx]
    pred_path = cfg.stage1_dir / f"{model_name}_test_predictions.csv"
    pred_df.to_csv(pred_path, index=False)

    inf_ms = benchmark_inference_ms(
        model=model,
        device=device,
        image_size=cfg.image_size,
        warmup=cfg.benchmark_warmup,
        runs=cfg.benchmark_runs,
    )

    print(
        f"  Acc: {acc * 100:.2f}% | Prec: {prec * 100:.2f}% | Rec: {rec * 100:.2f}% | "
        f"Macro F1: {macro_f1 * 100:.2f}% | Params: {param_info['total_params'] / 1e6:.2f}M | "
        f"Inferensi: {inf_ms:.2f} ms"
    )

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "model_name": model_name,
        "display_name": display,
        "accuracy": acc,
        "accuracy_pct": acc * 100.0,
        "macro_precision_pct": prec * 100.0,
        "macro_recall_pct": rec * 100.0,
        "macro_f1": macro_f1,
        "macro_f1_pct": macro_f1 * 100.0,
        "total_params": param_info["total_params"],
        "params_million": param_info["total_params"] / 1e6,
        "inference_ms": inf_ms,
        "device": str(device),
        "confusion_matrix_path": str(cm_path),
        "classification_report_path": str(report_path),
        "predictions_path": str(pred_path),
    }


def export_table_4_1(
    results_df: pd.DataFrame,
    cfg: ExperimentConfig,
) -> Tuple[Path, Path]:
    """Export Table 4.1 comparison metrics to CSV and ready-to-paste Markdown."""
    csv_path = cfg.tables_dir / "tabel_4_1_perbandingan_model.csv"
    md_path = cfg.tables_dir / "tabel_4_1_perbandingan_model.md"

    export_df = results_df[
        [
            "display_name",
            "accuracy_pct",
            "macro_precision_pct",
            "macro_recall_pct",
            "macro_f1_pct",
            "params_million",
            "inference_ms",
            "device",
        ]
    ].copy()
    export_df.to_csv(csv_path, index=False)

    lines = [
        "# Tabel 4.1 Perbandingan Performa Model Klasifikasi (Tahap 1)",
        "",
        "| Arsitektur Model | Akurasi (%) | Macro Precision (%) | Macro Recall (%) | Macro F1-Score (%) | Jumlah Parameter | Waktu Inferensi (ms) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, row in export_df.iterrows():
        lines.append(
            f"| {row['display_name']} | {row['accuracy_pct']:.2f} | "
            f"{row['macro_precision_pct']:.2f} | {row['macro_recall_pct']:.2f} | "
            f"{row['macro_f1_pct']:.2f} | ~{row['params_million']:.2f} Juta | "
            f"{row['inference_ms']:.2f} |"
        )
    lines.append("")
    lines.append(
        f"> Perangkat pengukuran waktu inferensi: `{export_df['device'].iloc[0]}` "
        f"(batch size = 1, warmup = {cfg.benchmark_warmup}, runs = {cfg.benchmark_runs})."
    )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"\n[TABEL 4.1] CSV     : {csv_path}")
    print(f"[TABEL 4.1] Markdown: {md_path}")
    return csv_path, md_path


def evaluate_all_stage1_models(
    cfg: ExperimentConfig,
    model_names: Optional[Sequence[str]] = None,
) -> Tuple[pd.DataFrame, str]:
    """Evaluate all trained Stage 1 models and select the best architecture."""
    cfg.ensure_dirs()
    seed_everything(cfg.seed)
    device = get_device()
    selected_models = list(model_names) if model_names else list(cfg.model_names)

    splits_df = create_or_load_splits(cfg)
    loaders, _ = build_dataloaders(cfg, splits_df, return_path_eval=True)

    rows = [
        evaluate_single_model(cfg, model_name, loaders["test"], device)
        for model_name in selected_models
    ]
    results_df = pd.DataFrame(rows)
    results_df = results_df.sort_values(
        by=["macro_f1", "accuracy", "inference_ms"],
        ascending=[False, False, True],
    ).reset_index(drop=True)

    export_table_4_1(results_df, cfg)
    comp_path = plot_stage1_comparison(results_df, cfg)
    print(f"[PLOT] Grafik perbandingan Tahap 1: {comp_path}")

    best_row = results_df.iloc[0].to_dict()
    best_model_name = str(best_row["model_name"])
    best_info_path = cfg.stage1_dir / "best_model_info.json"
    with best_info_path.open("w", encoding="utf-8") as f:
        json.dump(best_row, f, indent=2)

    print(
        f"\n[MODEL TERBAIK] {best_row['display_name']} ({best_model_name}) | "
        f"Acc {best_row['accuracy_pct']:.2f}% | Macro F1 {best_row['macro_f1_pct']:.2f}% | "
        f"Inferensi {best_row['inference_ms']:.2f} ms"
    )
    print(f"[INFO] Disimpan ke: {best_info_path}")
    return results_df, best_model_name


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluasi semua model Tahap 1 pada test set dan ekspor Tabel 4.1."
    )
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--models", nargs="+", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = get_config(data_dir=args.data_dir, output_dir=args.output_dir)
    evaluate_all_stage1_models(cfg, model_names=args.models)


if __name__ == "__main__":
    main()
