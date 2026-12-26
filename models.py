"""Model factory, Grad-CAM target layer selector, parameter counter,
and checkpoint loader for Stage 1 transfer-learning architectures.
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
from torchvision import models

from config import ExperimentConfig


def create_model(
    model_name: str,
    num_classes: int,
    pretrained: bool = True,
) -> nn.Module:
    """Build a transfer-learning CNN with a custom classification head."""
    key = model_name.lower()

    if key == "mobilenetv3_large":
        weights = models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v3_large(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
        return model

    if key == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
        return model

    if key == "resnet50":
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        model = models.resnet50(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
        return model

    raise ValueError(
        f"Arsitektur '{model_name}' tidak didukung. "
        "Pilihan: 'mobilenetv3_large', 'efficientnet_b0', 'resnet50'."
    )


def get_gradcam_target_layer(model: nn.Module, model_name: str) -> nn.Module:
    """Return the final convolutional block used for Grad-CAM attribution."""
    key = model_name.lower()
    if key in ("mobilenetv3_large", "efficientnet_b0"):
        return model.features[-1]
    if key == "resnet50":
        return model.layer4[-1]
    raise ValueError(
        f"Target layer Grad-CAM belum didefinisikan untuk arsitektur '{model_name}'."
    )


def count_parameters(model: nn.Module) -> Dict[str, int]:
    """Return total and trainable parameter counts for a PyTorch model."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total_params": int(total), "trainable_params": int(trainable)}


def load_trained_model(
    cfg: ExperimentConfig,
    model_name: str,
    device: torch.device,
) -> nn.Module:
    """Load the best saved Stage 1 checkpoint for the given architecture."""
    ckpt_path = cfg.checkpoints_dir / f"{model_name}_best.pt"
    if not ckpt_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint tidak ditemukan: {ckpt_path}. Jalankan train_stage1.py terlebih dahulu."
        )

    model = create_model(
        model_name=model_name,
        num_classes=len(cfg.class_names),
        pretrained=False,
    )
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    state_dict = (
        checkpoint["model_state_dict"]
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint
        else checkpoint
    )
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model
