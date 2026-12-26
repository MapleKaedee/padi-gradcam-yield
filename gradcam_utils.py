"""Pure-PyTorch Grad-CAM implementation, HSV leaf-mask segmentation,
Option-B severity proxy (S_inf) extraction, and publication-grade visualizations.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from tqdm import tqdm

from config import ExperimentConfig, get_config, get_device, seed_everything
from dataset import create_or_load_splits, resolve_images_root
from models import get_gradcam_target_layer, load_trained_model


class GradCAM:
    """Pure-PyTorch Grad-CAM using forward hooks + tensor gradient hooks.

    Avoids register_full_backward_hook to prevent inplace-activation errors
    in MobileNetV3, EfficientNet, and ResNet blocks.
    """

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer
        self._activations: Optional[torch.Tensor] = None
        self._gradients: Optional[torch.Tensor] = None
        self._forward_handle = target_layer.register_forward_hook(self._save_activation)

    def _save_activation(
        self,
        _module: nn.Module,
        _inputs: Tuple[torch.Tensor, ...],
        output: torch.Tensor,
    ) -> None:
        self._activations = output
        if output.requires_grad:
            output.register_hook(self._save_gradient)

    def _save_gradient(self, grad: torch.Tensor) -> None:
        self._gradients = grad

    def remove_hooks(self) -> None:
        if self._forward_handle is not None:
            self._forward_handle.remove()
            self._forward_handle = None

    def __enter__(self) -> "GradCAM":
        return self

    def __exit__(self, _exc_type, _exc_val, _exc_tb) -> None:
        self.remove_hooks()

    def generate(
        self,
        input_tensor: torch.Tensor,
        class_idx: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray, int]:
        """Compute normalized Grad-CAM heatmap in [0, 1] for a single image tensor.

        Args:
            input_tensor: Shape (1, C, H, W) on the same device as the model.
            class_idx: Target class index; if None, uses argmax predicted class.

        Returns:
            Tuple of (heatmap [H, W] float32 in [0, 1], probs [K] float32, target_idx).
        """
        if input_tensor.ndim != 4 or input_tensor.size(0) != 1:
            raise ValueError(
                f"GradCAM.generate mengharapkan tensor (1, C, H, W), diterima {tuple(input_tensor.shape)}"
            )

        self.model.eval()
        self.model.zero_grad(set_to_none=True)
        self._activations = None
        self._gradients = None

        with torch.enable_grad():
            x = input_tensor.detach().requires_grad_(True)
            logits = self.model(x)
            probs = F.softmax(logits.float(), dim=1)
            pred_idx = int(torch.argmax(probs, dim=1).item())
            target_idx = pred_idx if class_idx is None else int(class_idx)

            score = logits[0, target_idx]
            score.backward()

            if self._activations is None or self._gradients is None:
                raise RuntimeError(
                    "Grad-CAM gagal menangkap aktivasi atau gradien dari target layer."
                )

            grads = self._gradients.detach().float()
            acts = self._activations.detach().float()

            weights = grads.mean(dim=(2, 3), keepdim=True)
            cam = (weights * acts).sum(dim=1, keepdim=True)
            cam = F.relu(cam)
            cam = F.interpolate(
                cam,
                size=(input_tensor.size(2), input_tensor.size(3)),
                mode="bilinear",
                align_corners=False,
            )
            cam_np = cam[0, 0].cpu().numpy()

        cam_min = float(cam_np.min())
        cam_max = float(cam_np.max())
        if cam_max - cam_min > 1e-8:
            cam_np = (cam_np - cam_min) / (cam_max - cam_min)
        else:
            cam_np = np.zeros_like(cam_np, dtype=np.float32)

        probs_np = probs[0].detach().cpu().numpy().astype(np.float32)
        return cam_np.astype(np.float32), probs_np, target_idx


def segment_leaf_mask(
    rgb_image: np.ndarray,
    min_area_ratio: float = 0.05,
) -> Tuple[np.ndarray, bool]:
    """Segment rice leaf area including green foliage and yellow/brown lesions.

    Returns:
        (boolean leaf mask [H, W], used_fallback bool).
    """
    hsv = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2HSV)

    # Healthy / mildly chlorotic green-yellow leaf tissue
    green_yellow_mask = cv2.inRange(
        hsv,
        np.array([20, 35, 35], dtype=np.uint8),
        np.array([95, 255, 255], dtype=np.uint8),
    )
    # Yellow-brown necrotic lesion tissue (blast, brown spot, BLB, tungro)
    lesion_mask = cv2.inRange(
        hsv,
        np.array([8, 45, 40], dtype=np.uint8),
        np.array([30, 255, 230], dtype=np.uint8),
    )
    combined = cv2.bitwise_or(green_yellow_mask, lesion_mask)

    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, close_kernel)
    combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN, open_kernel)

    area_ratio = float((combined > 0).mean())
    if area_ratio < min_area_ratio:
        return np.ones(rgb_image.shape[:2], dtype=bool), True
    return (combined > 0), False


def compute_severity_score(
    gradcam: GradCAM,
    input_tensor: torch.Tensor,
    rgb_image: np.ndarray,
    class_names: Sequence[str],
    normal_class: str = "normal",
    threshold: float = 0.5,
    min_leaf_ratio: float = 0.05,
) -> Dict[str, object]:
    """Compute leaf-masked Grad-CAM severity proxy S_inf using Option B.

    Option B:
    - Generate predicted-class Grad-CAM heatmap for XAI visual verification.
    - If predicted class is `normal`, also compute Grad-CAM for the highest-probability
      disease class so S_inf reflects latent disease activation.
    - Compute active ratio = (#pixels where disease_heatmap >= threshold inside leaf_mask)
      / (#pixels inside leaf_mask).
    - Dampen smoothly by (1 - P(normal)) so healthy predictions approach 0.
    """
    normal_idx = list(class_names).index(normal_class)
    disease_indices = [i for i in range(len(class_names)) if i != normal_idx]

    pred_heatmap, probs, pred_idx = gradcam.generate(input_tensor, class_idx=None)
    pred_label = class_names[pred_idx]
    p_normal = float(probs[normal_idx])

    if pred_idx == normal_idx:
        best_disease_idx = max(disease_indices, key=lambda i: float(probs[i]))
        disease_heatmap, _, _ = gradcam.generate(input_tensor, class_idx=best_disease_idx)
    else:
        best_disease_idx = pred_idx
        disease_heatmap = pred_heatmap

    leaf_mask, used_fallback = segment_leaf_mask(rgb_image, min_area_ratio=min_leaf_ratio)
    leaf_area = int(leaf_mask.sum())
    active_on_leaf = int(((disease_heatmap >= threshold) & leaf_mask).sum())
    raw_area_ratio = float(active_on_leaf / max(leaf_area, 1))
    s_inf = float(np.clip(raw_area_ratio * (1.0 - p_normal), 0.0, 1.0))

    return {
        "pred_idx": pred_idx,
        "pred_label": pred_label,
        "pred_prob": float(probs[pred_idx]),
        "probs": probs,
        "p_normal": p_normal,
        "disease_cam_class": class_names[best_disease_idx],
        "leaf_mask": leaf_mask,
        "leaf_area_ratio": float(leaf_mask.mean()),
        "used_fallback_mask": used_fallback,
        "raw_area_ratio": raw_area_ratio,
        "s_inf": s_inf,
        "pred_heatmap": pred_heatmap,
        "disease_heatmap": disease_heatmap,
    }


def _create_overlay(rgb_image: np.ndarray, heatmap: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Blend a [0, 1] Grad-CAM heatmap over an RGB uint8 image."""
    heatmap_uint8 = np.uint8(np.clip(heatmap, 0.0, 1.0) * 255)
    heatmap_bgr = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(rgb_image, 1.0 - alpha, heatmap_rgb, alpha, 0.0)
    return overlay


def _load_image_and_tensor(
    img_path: Path,
    image_size: int,
    norm_transform: transforms.Compose,
    device: torch.device,
) -> Tuple[np.ndarray, torch.Tensor]:
    """Load an RGB image resized to (image_size, image_size) and its normalized tensor."""
    with Image.open(img_path) as img:
        resized = img.convert("RGB").resize((image_size, image_size), Image.Resampling.BILINEAR)
    rgb_np = np.array(resized, dtype=np.uint8)
    tensor = norm_transform(resized).unsqueeze(0).to(device)
    return rgb_np, tensor


def _resolve_best_model_name(cfg: ExperimentConfig, model_name: Optional[str]) -> str:
    """Return explicit model_name or load the best model selected in Stage 1 evaluation."""
    if model_name:
        return model_name
    best_info_path = cfg.stage1_dir / "best_model_info.json"
    if best_info_path.is_file():
        with best_info_path.open("r", encoding="utf-8") as f:
            info = json.load(f)
        return str(info["model_name"])
    raise FileNotFoundError(
        f"File {best_info_path} tidak ditemukan. Jalankan evaluate_stage1.py atau beri --model."
    )


def extract_gradcam_features(
    cfg: ExperimentConfig,
    model_name: Optional[str] = None,
    splits: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Extract out-of-sample predictions, probabilities, and Grad-CAM S_inf scores."""
    cfg.ensure_dirs()
    seed_everything(cfg.seed)
    device = get_device()
    selected_model = _resolve_best_model_name(cfg, model_name)
    target_splits = tuple(splits) if splits else cfg.stage2_source_splits

    splits_df = create_or_load_splits(cfg)
    images_root = resolve_images_root(cfg.data_dir, cfg.class_names)
    eval_df = splits_df[splits_df["split"].isin(target_splits)].reset_index(drop=True)

    model = load_trained_model(cfg, selected_model, device)
    target_layer = get_gradcam_target_layer(model, selected_model)
    norm_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=cfg.imagenet_mean, std=cfg.imagenet_std),
        ]
    )

    print(
        f"\n[GRAD-CAM] Model: {selected_model} | Splits: {list(target_splits)} "
        f"({len(eval_df)} citra) | tau={cfg.gradcam_threshold}"
    )

    records: List[Dict[str, object]] = []
    with GradCAM(model, target_layer) as gradcam:
        for row in tqdm(eval_df.itertuples(index=False), total=len(eval_df), desc="  Ekstrak S_inf"):
            img_path = images_root / str(row.rel_path)
            rgb_np, input_tensor = _load_image_and_tensor(
                img_path, cfg.image_size, norm_transform, device
            )
            res = compute_severity_score(
                gradcam=gradcam,
                input_tensor=input_tensor,
                rgb_image=rgb_np,
                class_names=cfg.class_names,
                normal_class=cfg.normal_class,
                threshold=cfg.gradcam_threshold,
                min_leaf_ratio=cfg.leaf_mask_min_ratio,
            )

            rec: Dict[str, object] = {
                "rel_path": str(row.rel_path),
                "split": str(row.split),
                "true_label": str(row.label),
                "true_idx": int(row.label_idx),
                "pred_label": str(res["pred_label"]),
                "pred_idx": int(res["pred_idx"]),
                "pred_prob": float(res["pred_prob"]),
                "is_correct": bool(int(res["pred_idx"]) == int(row.label_idx)),
                "p_normal": float(res["p_normal"]),
                "disease_cam_class": str(res["disease_cam_class"]),
                "leaf_area_ratio": float(res["leaf_area_ratio"]),
                "used_fallback_mask": bool(res["used_fallback_mask"]),
                "raw_area_ratio": float(res["raw_area_ratio"]),
                "s_inf": float(res["s_inf"]),
                "model_name": selected_model,
            }
            probs = res["probs"]
            for idx, cls_name in enumerate(cfg.class_names):
                rec[f"prob_{cls_name}"] = float(probs[idx])
            records.append(rec)

    features_df = pd.DataFrame(records)
    features_path = cfg.gradcam_dir / "stage1_gradcam_features.csv"
    features_df.to_csv(features_path, index=False)

    summary_df = (
        features_df.groupby("true_label")["s_inf"]
        .agg(["count", "mean", "std", "min", "median", "max"])
        .reset_index()
    )
    summary_path = cfg.tables_dir / "ringkasan_skor_sinf_per_kelas.csv"
    summary_df.to_csv(summary_path, index=False)

    fallback_pct = float(features_df["used_fallback_mask"].mean() * 100.0)
    print(f"[GRAD-CAM] Fitur disimpan ke  : {features_path}")
    print(f"[GRAD-CAM] Ringkasan S_inf    : {summary_path}")
    print(f"[GRAD-CAM] Fallback mask daun : {fallback_pct:.2f}% citra")
    print(summary_df.to_string(index=False))
    return features_df


def _render_gradcam_grid(
    sample_df: pd.DataFrame,
    title: str,
    out_path: Path,
    cfg: ExperimentConfig,
    gradcam: GradCAM,
    images_root: Path,
    norm_transform: transforms.Compose,
    device: torch.device,
) -> Path:
    """Render a 4-column Grad-CAM grid: Original | Leaf Mask | Heatmap | Overlay."""
    n_rows = len(sample_df)
    fig, axes = plt.subplots(n_rows, 4, figsize=(13.5, 3.0 * n_rows), squeeze=False)
    col_titles = [
        "Citra Asli",
        "Mask Daun (HSV)",
        "Heatmap Grad-CAM",
        f"Overlay (τ={cfg.gradcam_threshold})",
    ]
    for c_idx, col_title in enumerate(col_titles):
        axes[0, c_idx].set_title(col_title, fontsize=11, fontweight="bold", pad=8)

    for r_idx, row in enumerate(sample_df.itertuples(index=False)):
        img_path = images_root / str(row.rel_path)
        rgb_np, input_tensor = _load_image_and_tensor(
            img_path, cfg.image_size, norm_transform, device
        )
        res = compute_severity_score(
            gradcam=gradcam,
            input_tensor=input_tensor,
            rgb_image=rgb_np,
            class_names=cfg.class_names,
            normal_class=cfg.normal_class,
            threshold=cfg.gradcam_threshold,
            min_leaf_ratio=cfg.leaf_mask_min_ratio,
        )
        overlay = _create_overlay(rgb_np, res["pred_heatmap"], alpha=0.45)

        mask_vis = rgb_np.copy()
        leaf_mask = res["leaf_mask"]
        mask_vis[~leaf_mask] = (mask_vis[~leaf_mask] * 0.25).astype(np.uint8)

        true_disp = cfg.display_names.get(str(row.true_label), str(row.true_label))
        pred_disp = cfg.display_names.get(str(res["pred_label"]), str(res["pred_label"]))
        status_tag = "BENAR" if str(row.true_label) == str(res["pred_label"]) else "SALAH"
        fallback_tag = " [FB]" if res["used_fallback_mask"] else ""

        axes[r_idx, 0].imshow(rgb_np)
        axes[r_idx, 0].set_ylabel(
            f"{status_tag}\nAktual: {true_disp}\nPred: {pred_disp} ({res['pred_prob']*100:.1f}%)",
            fontsize=8.5,
            rotation=0,
            labelpad=68,
            va="center",
            ha="right",
        )
        axes[r_idx, 1].imshow(mask_vis)
        axes[r_idx, 1].set_xlabel(
            f"Luas daun: {res['leaf_area_ratio']*100:.1f}%{fallback_tag}", fontsize=8.5
        )
        axes[r_idx, 2].imshow(res["pred_heatmap"], cmap="jet", vmin=0.0, vmax=1.0)
        axes[r_idx, 2].set_xlabel(f"Raw ratio: {res['raw_area_ratio']:.3f}", fontsize=8.5)
        axes[r_idx, 3].imshow(overlay)
        axes[r_idx, 3].set_xlabel(
            f"S_inf = {res['s_inf']:.3f} | P(normal) = {res['p_normal']:.2f}",
            fontsize=8.5,
            fontweight="bold",
        )

        for c_idx in range(4):
            axes[r_idx, c_idx].set_xticks([])
            axes[r_idx, c_idx].set_yticks([])

    fig.suptitle(title, fontsize=13.5, fontweight="bold", y=1.005)
    plt.tight_layout(rect=[0.09, 0.0, 1.0, 0.995])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_gradcam_visualizations(
    cfg: ExperimentConfig,
    features_df: pd.DataFrame,
    model_name: Optional[str] = None,
) -> Dict[str, Path]:
    """Generate per-class Grad-CAM grid, misclassification grid, and S_inf boxplot."""
    cfg.ensure_dirs()
    device = get_device()
    selected_model = _resolve_best_model_name(cfg, model_name)
    images_root = resolve_images_root(cfg.data_dir, cfg.class_names)
    model = load_trained_model(cfg, selected_model, device)
    target_layer = get_gradcam_target_layer(model, selected_model)
    norm_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=cfg.imagenet_mean, std=cfg.imagenet_std),
        ]
    )

    saved_paths: Dict[str, Path] = {}
    display_model = cfg.model_display_names.get(selected_model, selected_model)

    # Prefer test split samples for visual grids when available
    vis_pool = (
        features_df[features_df["split"] == "test"]
        if (features_df["split"] == "test").any()
        else features_df
    )

    correct_samples: List[pd.DataFrame] = []
    for cls_name in cfg.class_names:
        sub = vis_pool[(vis_pool["true_label"] == cls_name) & (vis_pool["is_correct"])]
        if sub.empty:
            sub = features_df[(features_df["true_label"] == cls_name) & (features_df["is_correct"])]
        if not sub.empty:
            n_pick = min(cfg.gradcam_samples_per_class, len(sub))
            picked = sub.sort_values("pred_prob", ascending=False).head(n_pick)
            correct_samples.append(picked)

    with GradCAM(model, target_layer) as gradcam:
        if correct_samples:
            per_class_df = pd.concat(correct_samples, ignore_index=True)
            grid_path = cfg.gradcam_dir / "gradcam_grid_per_class.png"
            _render_gradcam_grid(
                sample_df=per_class_df,
                title=f"Validasi Visual Grad-CAM per Kelas — {display_model}",
                out_path=grid_path,
                cfg=cfg,
                gradcam=gradcam,
                images_root=images_root,
                norm_transform=norm_transform,
                device=device,
            )
            saved_paths["per_class_grid"] = grid_path
            print(f"[VISUAL] Grid Grad-CAM per kelas  : {grid_path}")

        mis_df = vis_pool[~vis_pool["is_correct"]]
        if mis_df.empty:
            mis_df = features_df[~features_df["is_correct"]]
        if not mis_df.empty:
            n_mis = min(cfg.gradcam_misclassified_samples, len(mis_df))
            mis_picked = mis_df.sort_values("pred_prob", ascending=False).head(n_mis)
            mis_path = cfg.gradcam_dir / "gradcam_grid_misclassified.png"
            _render_gradcam_grid(
                sample_df=mis_picked,
                title=f"Analisis Kesalahan Klasifikasi (Grad-CAM) — {display_model}",
                out_path=mis_path,
                cfg=cfg,
                gradcam=gradcam,
                images_root=images_root,
                norm_transform=norm_transform,
                device=device,
            )
            saved_paths["misclassified_grid"] = mis_path
            print(f"[VISUAL] Grid misclassification     : {mis_path}")
        else:
            print("[VISUAL] Tidak ditemukan kesalahan klasifikasi pada split evaluasi.")

    # Boxplot distribution of S_inf across true classes
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    order = list(cfg.class_names)
    labels = [cfg.display_names.get(c, c) for c in order]
    sns.boxplot(
        data=features_df,
        x="true_label",
        y="s_inf",
        order=order,
        color="#A6CEE3",
        showfliers=False,
        ax=ax,
    )
    sns.stripplot(
        data=features_df,
        x="true_label",
        y="s_inf",
        order=order,
        color="#1F78B4",
        size=2.2,
        alpha=0.25,
        jitter=0.25,
        ax=ax,
    )
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_xlabel("Kelas Aktual")
    ax.set_ylabel("Skor Keparahan Proksi Grad-CAM (S_inf)")
    ax.set_title(f"Distribusi Skor S_inf per Kelas — {display_model} (Opsi B, τ={cfg.gradcam_threshold})")
    ax.set_ylim(-0.03, 1.03)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    box_path = cfg.gradcam_dir / "sinf_distribution_per_class.png"
    fig.savefig(box_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved_paths["sinf_boxplot"] = box_path
    print(f"[VISUAL] Boxplot distribusi S_inf : {box_path}")

    return saved_paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ekstraksi fitur keparahan Grad-CAM (S_inf Opsi B) dan visualisasi."
    )
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Nama model (default: otomatis pilih model terbaik Tahap 1).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = get_config(data_dir=args.data_dir, output_dir=args.output_dir)
    features_df = extract_gradcam_features(cfg, model_name=args.model)
    generate_gradcam_visualizations(cfg, features_df, model_name=args.model)


if __name__ == "__main__":
    main()
