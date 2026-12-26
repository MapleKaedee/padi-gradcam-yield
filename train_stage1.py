"""Stage 1 training script: transfer learning on Paddy Doctor (5 classes)
with Weighted Cross-Entropy loss, AdamW, CosineAnnealingLR, AMP, and early stopping.
"""

from __future__ import annotations

import argparse
import gc
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import ExperimentConfig, get_config, get_device, seed_everything
from dataset import build_dataloaders, compute_class_weights, create_or_load_splits
from models import count_parameters, create_model


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    amp_enabled: bool,
) -> Tuple[float, float, float]:
    """Run one training epoch and return (loss, accuracy, macro_f1)."""
    model.train()
    running_loss = 0.0
    all_preds: List[np.ndarray] = []
    all_targets: List[np.ndarray] = []

    progress = tqdm(loader, desc="  Train", leave=False)
    for images, targets in progress:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
            logits = model(images)
            loss = criterion(logits, targets)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        batch_size = images.size(0)
        running_loss += loss.item() * batch_size
        preds = torch.argmax(logits, dim=1)
        all_preds.append(preds.detach().cpu().numpy())
        all_targets.append(targets.detach().cpu().numpy())
        progress.set_postfix(loss=f"{loss.item():.4f}")

    y_true = np.concatenate(all_targets)
    y_pred = np.concatenate(all_preds)
    avg_loss = running_loss / max(len(y_true), 1)
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    return avg_loss, acc, macro_f1


@torch.inference_mode()
def validate_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    amp_enabled: bool,
) -> Tuple[float, float, float]:
    """Run one validation epoch and return (loss, accuracy, macro_f1)."""
    model.eval()
    running_loss = 0.0
    all_preds: List[np.ndarray] = []
    all_targets: List[np.ndarray] = []

    progress = tqdm(loader, desc="  Val  ", leave=False)
    for images, targets in progress:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
            logits = model(images)
            loss = criterion(logits, targets)

        batch_size = images.size(0)
        running_loss += loss.item() * batch_size
        preds = torch.argmax(logits, dim=1)
        all_preds.append(preds.detach().cpu().numpy())
        all_targets.append(targets.detach().cpu().numpy())

    y_true = np.concatenate(all_targets)
    y_pred = np.concatenate(all_preds)
    avg_loss = running_loss / max(len(y_true), 1)
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    return avg_loss, acc, macro_f1


def plot_training_curves(
    history_df: pd.DataFrame,
    model_name: str,
    cfg: ExperimentConfig,
) -> Path:
    """Save 300-dpi training and validation Loss, Accuracy, and Macro F1 curves."""
    display = cfg.model_display_names.get(model_name, model_name)
    epochs = history_df["epoch"]

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    axes[0].plot(epochs, history_df["train_loss"], label="Train Loss", linewidth=2)
    axes[0].plot(epochs, history_df["val_loss"], label="Val Loss", linewidth=2)
    axes[0].set_title(f"{display} - Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Weighted CE Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, history_df["train_acc"] * 100, label="Train Acc", linewidth=2)
    axes[1].plot(epochs, history_df["val_acc"] * 100, label="Val Acc", linewidth=2)
    axes[1].set_title(f"{display} - Accuracy (%)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    axes[2].plot(epochs, history_df["train_macro_f1"] * 100, label="Train Macro F1", linewidth=2)
    axes[2].plot(epochs, history_df["val_macro_f1"] * 100, label="Val Macro F1", linewidth=2)
    best_idx = history_df["val_macro_f1"].idxmax()
    best_ep = history_df.loc[best_idx, "epoch"]
    best_f1 = history_df.loc[best_idx, "val_macro_f1"] * 100
    axes[2].scatter([best_ep], [best_f1], color="red", zorder=5, label=f"Best Ep {best_ep}")
    axes[2].set_title(f"{display} - Macro F1 (%)")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Macro F1 (%)")
    axes[2].legend()
    axes[2].grid(alpha=0.3)

    plt.tight_layout()
    out_path = cfg.stage1_dir / f"{model_name}_training_curves.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def train_single_model(
    cfg: ExperimentConfig,
    model_name: str,
    loaders: Dict[str, DataLoader],
    class_weights: Optional[torch.Tensor],
    device: torch.device,
) -> Dict[str, object]:
    """Train one Stage 1 architecture and save its best checkpoint and logs."""
    seed_everything(cfg.seed)
    display = cfg.model_display_names.get(model_name, model_name)
    print(f"\n{'=' * 70}")
    print(f"[STAGE 1 TRAIN] Model: {display} ({model_name}) | Device: {device}")
    print(f"{'=' * 70}")

    model = create_model(
        model_name=model_name,
        num_classes=len(cfg.class_names),
        pretrained=True,
    ).to(device)
    param_info = count_parameters(model)
    print(
        f"  Total params: {param_info['total_params']:,} | "
        f"Trainable: {param_info['trainable_params']:,}"
    )

    if cfg.use_weighted_ce and class_weights is not None:
        criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
        print("  Loss: Weighted Cross-Entropy")
    else:
        criterion = nn.CrossEntropyLoss()
        print("  Loss: Standard Cross-Entropy")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=cfg.max_epochs,
        eta_min=cfg.learning_rate * 0.01,
    )
    amp_enabled = cfg.use_amp and device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=amp_enabled)

    ckpt_path = cfg.checkpoints_dir / f"{model_name}_best.pt"
    history_records: List[Dict[str, float]] = []
    best_val_f1 = -1.0
    best_epoch = 0
    patience_counter = 0
    start_time = time.time()

    for epoch in range(1, cfg.max_epochs + 1):
        ep_start = time.time()
        current_lr = optimizer.param_groups[0]["lr"]

        train_loss, train_acc, train_f1 = train_one_epoch(
            model, loaders["train"], criterion, optimizer, scaler, device, amp_enabled
        )
        val_loss, val_acc, val_f1 = validate_one_epoch(
            model, loaders["val"], criterion, device, amp_enabled
        )
        scheduler.step()
        ep_time = time.time() - ep_start

        history_records.append(
            {
                "epoch": epoch,
                "lr": current_lr,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "train_macro_f1": train_f1,
                "val_loss": val_loss,
                "val_acc": val_acc,
                "val_macro_f1": val_f1,
                "epoch_time_s": ep_time,
            }
        )

        marker = ""
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch
            patience_counter = 0
            torch.save(
                {
                    "model_name": model_name,
                    "model_state_dict": model.state_dict(),
                    "class_names": list(cfg.class_names),
                    "epoch": best_epoch,
                    "best_val_macro_f1": best_val_f1,
                    "val_loss": val_loss,
                    "val_acc": val_acc,
                    "total_params": param_info["total_params"],
                },
                ckpt_path,
            )
            marker = " * [BEST SAVED]"
        else:
            patience_counter += 1

        print(
            f"  Epoch {epoch:02d}/{cfg.max_epochs:02d} ({ep_time:.1f}s) | "
            f"LR {current_lr:.2e} | "
            f"Train Loss {train_loss:.4f} Acc {train_acc * 100:.2f}% F1 {train_f1 * 100:.2f}% | "
            f"Val Loss {val_loss:.4f} Acc {val_acc * 100:.2f}% F1 {val_f1 * 100:.2f}%{marker}"
        )

        if patience_counter >= cfg.early_stopping_patience:
            print(
                f"  [EARLY STOP] val_macro_f1 tidak membaik selama "
                f"{cfg.early_stopping_patience} epoch berturut-turut."
            )
            break

    total_time = time.time() - start_time
    history_df = pd.DataFrame(history_records)
    history_path = cfg.stage1_dir / f"{model_name}_history.csv"
    history_df.to_csv(history_path, index=False)
    curve_path = plot_training_curves(history_df, model_name, cfg)

    print(
        f"  [SELESAI] {display}: Best Epoch={best_epoch}, "
        f"Best Val Macro F1={best_val_f1 * 100:.2f}%, Waktu={total_time / 60:.2f} menit"
    )
    print(f"  Checkpoint : {ckpt_path}")
    print(f"  History CSV: {history_path}")
    print(f"  Kurva PNG  : {curve_path}")

    del model, optimizer, scheduler, scaler
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "model_name": model_name,
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_val_f1,
        "training_time_s": total_time,
        "checkpoint_path": str(ckpt_path),
        "history_path": str(history_path),
        "curve_path": str(curve_path),
    }


def train_all_stage1_models(
    cfg: ExperimentConfig,
    model_names: Optional[Sequence[str]] = None,
) -> Dict[str, Dict[str, object]]:
    """Train all configured Stage 1 architectures sequentially."""
    cfg.ensure_dirs()
    seed_everything(cfg.seed)
    device = get_device()
    selected_models = list(model_names) if model_names else list(cfg.model_names)

    splits_df = create_or_load_splits(cfg)
    loaders, _ = build_dataloaders(cfg, splits_df, return_path_eval=False)
    class_weights = (
        compute_class_weights(splits_df, cfg.class_names) if cfg.use_weighted_ce else None
    )
    if class_weights is not None:
        print("[CLASS WEIGHTS] Dihitung dari split train:")
        for cls_name, w in zip(cfg.class_names, class_weights.tolist()):
            print(f"  - {cls_name:<24}: {w:.4f}")

    results: Dict[str, Dict[str, object]] = {}
    for model_name in selected_models:
        results[model_name] = train_single_model(
            cfg=cfg,
            model_name=model_name,
            loaders=loaders,
            class_weights=class_weights,
            device=device,
        )
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Latih model klasifikasi Tahap 1 (MobileNetV3-Large, EfficientNetB0, ResNet50)."
    )
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Daftar arsitektur yang dilatih (default: semua 3 model).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = get_config(data_dir=args.data_dir, output_dir=args.output_dir)
    train_all_stage1_models(cfg, model_names=args.models)


if __name__ == "__main__":
    main()
