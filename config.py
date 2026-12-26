"""Central configuration and reproducibility helpers for the rice disease
classification, Grad-CAM severity extraction, and yield-loss prediction pipeline.
"""

from __future__ import annotations

import os
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch


@dataclass
class ExperimentConfig:
    """Configuration container for Stage 1, Grad-CAM, and Stage 2 experiments."""

    # Paths (override via env vars PADI_DATA_DIR / PADI_OUTPUT_DIR or CLI flags)
    project_root: Path = field(default_factory=lambda: Path(__file__).resolve().parent)
    data_dir: Path = field(
        default_factory=lambda: Path(os.environ.get("PADI_DATA_DIR", "./data/paddy_doctor"))
    )
    output_dir: Path = field(
        default_factory=lambda: Path(os.environ.get("PADI_OUTPUT_DIR", "./outputs"))
    )
    stage2_real_csv: Optional[Path] = None

    # Reproducibility
    seed: int = 42

    # Stage 1 dataset: Paddy Doctor (5 classes matching draft manuscript)
    kaggle_competition: str = "paddy-disease-classification"
    class_names: Tuple[str, ...] = (
        "normal",
        "bacterial_leaf_blight",
        "blast",
        "brown_spot",
        "tungro",
    )
    normal_class: str = "normal"
    display_names: Dict[str, str] = field(
        default_factory=lambda: {
            "normal": "Normal (Sehat)",
            "bacterial_leaf_blight": "Bacterial Leaf Blight",
            "blast": "Blast",
            "brown_spot": "Brown Spot",
            "tungro": "Tungro",
        }
    )

    # Preprocessing and stratified split ratios
    image_size: int = 224
    imagenet_mean: Tuple[float, float, float] = (0.485, 0.456, 0.406)
    imagenet_std: Tuple[float, float, float] = (0.229, 0.224, 0.225)
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15

    # Stage 1 models
    model_names: Tuple[str, ...] = (
        "mobilenetv3_large",
        "efficientnet_b0",
        "resnet50",
    )
    model_display_names: Dict[str, str] = field(
        default_factory=lambda: {
            "mobilenetv3_large": "MobileNetV3-Large",
            "efficientnet_b0": "EfficientNetB0",
            "resnet50": "ResNet50",
        }
    )

    # Stage 1 training hyperparameters
    batch_size: int = 32
    num_workers: int = 2
    max_epochs: int = 25
    learning_rate: float = 1e-4
    weight_decay: float = 1e-2
    early_stopping_patience: int = 5
    use_amp: bool = True
    use_weighted_ce: bool = True
    rotation_degrees: float = 20.0
    brightness_jitter: float = 0.2
    contrast_jitter: float = 0.2

    # Inference latency benchmarking (batch size 1)
    benchmark_warmup: int = 30
    benchmark_runs: int = 200

    # Grad-CAM & leaf-masked severity proxy (S_inf, Option B)
    gradcam_threshold: float = 0.5
    leaf_mask_min_ratio: float = 0.05
    gradcam_samples_per_class: int = 3
    gradcam_misclassified_samples: int = 6

    # Stage 2 yield-loss prediction & ablation study
    stage2_source_splits: Tuple[str, ...] = ("val", "test")
    cv_folds: int = 5
    growth_stages: Tuple[str, ...] = (
        "vegetatif",
        "generatif",
        "pengisian_bulir",
        "pematangan",
    )

    # PyTorch TabularMLP hyperparameters
    mlp_hidden_dims: Tuple[int, ...] = (64, 32)
    mlp_dropout: float = 0.2
    mlp_lr: float = 1e-3
    mlp_weight_decay: float = 1e-4
    mlp_epochs: int = 120
    mlp_batch_size: int = 64
    mlp_patience: int = 15

    # XGBoost Regressor hyperparameters
    xgb_params: Dict[str, object] = field(
        default_factory=lambda: {
            "n_estimators": 300,
            "learning_rate": 0.05,
            "max_depth": 4,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_alpha": 0.1,
            "reg_lambda": 1.0,
            "objective": "reg:squarederror",
            "n_jobs": -1,
        }
    )

    def __post_init__(self) -> None:
        self.project_root = Path(self.project_root).resolve()
        self.data_dir = Path(self.data_dir)
        self.output_dir = Path(self.output_dir)
        if self.stage2_real_csv is not None:
            self.stage2_real_csv = Path(self.stage2_real_csv)

        total_ratio = self.train_ratio + self.val_ratio + self.test_ratio
        if not np.isclose(total_ratio, 1.0):
            raise ValueError(
                f"Split ratios must sum to 1.0, got {total_ratio:.4f}"
            )
        if self.normal_class not in self.class_names:
            raise ValueError(
                f"normal_class '{self.normal_class}' must be in class_names."
            )

    @property
    def checkpoints_dir(self) -> Path:
        return self.output_dir / "checkpoints"

    @property
    def stage1_dir(self) -> Path:
        return self.output_dir / "stage1"

    @property
    def gradcam_dir(self) -> Path:
        return self.output_dir / "gradcam"

    @property
    def stage2_dir(self) -> Path:
        return self.output_dir / "stage2"

    @property
    def tables_dir(self) -> Path:
        return self.output_dir / "tables"

    def ensure_dirs(self) -> None:
        """Create all output subdirectories if they do not exist."""
        for directory in (
            self.output_dir,
            self.checkpoints_dir,
            self.stage1_dir,
            self.gradcam_dir,
            self.stage2_dir,
            self.tables_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


def get_config(
    data_dir: Optional[str | Path] = None,
    output_dir: Optional[str | Path] = None,
    stage2_real_csv: Optional[str | Path] = None,
) -> ExperimentConfig:
    """Create an ExperimentConfig with optional path overrides."""
    kwargs: Dict[str, object] = {}
    if data_dir is not None:
        kwargs["data_dir"] = Path(data_dir)
    if output_dir is not None:
        kwargs["output_dir"] = Path(output_dir)
    if stage2_real_csv is not None:
        kwargs["stage2_real_csv"] = Path(stage2_real_csv)

    cfg = ExperimentConfig(**kwargs)
    cfg.ensure_dirs()
    return cfg


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducible runs."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """Select CUDA GPU if available, otherwise fall back to CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
