"""Dataset utilities, deterministic stratified splitting, transforms,
class-weight computation, and PyTorch DataLoaders for Stage 1.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from config import ExperimentConfig


VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def resolve_images_root(data_dir: Path, class_names: Sequence[str]) -> Path:
    """Locate the directory that directly contains the configured class folders."""
    data_dir = Path(data_dir)
    candidates = [
        data_dir / "train_images",
        data_dir,
        data_dir / "paddy-disease-classification" / "train_images",
        data_dir / "train",
    ]
    for candidate in candidates:
        if candidate.is_dir() and all((candidate / c).is_dir() for c in class_names):
            return candidate
    raise FileNotFoundError(
        f"Tidak dapat menemukan folder 5 kelas target {list(class_names)} di bawah {data_dir}. "
        "Pastikan dataset Paddy Doctor sudah diekstrak dengan benar."
    )


def _scan_image_records(images_root: Path, class_names: Sequence[str]) -> pd.DataFrame:
    """Collect sorted image file records relative to images_root."""
    records = []
    for class_idx, cls_name in enumerate(class_names):
        cls_dir = images_root / cls_name
        files = sorted(
            p
            for p in cls_dir.iterdir()
            if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS
        )
        if not files:
            raise ValueError(f"Kelas '{cls_name}' tidak memiliki citra di {cls_dir}")
        for img_path in files:
            records.append(
                {
                    "rel_path": img_path.relative_to(images_root).as_posix(),
                    "label": cls_name,
                    "label_idx": class_idx,
                }
            )
    return pd.DataFrame(records)


def create_or_load_splits(
    cfg: ExperimentConfig,
    force_resplit: bool = False,
) -> pd.DataFrame:
    """Create or load deterministic stratified 70/15/15 train/val/test splits."""
    splits_path = cfg.stage1_dir / "splits.csv"
    images_root = resolve_images_root(cfg.data_dir, cfg.class_names)

    if splits_path.is_file() and not force_resplit:
        df = pd.read_csv(splits_path)
        required_cols = {"rel_path", "label", "label_idx", "split"}
        if required_cols.issubset(df.columns):
            loaded_classes = set(df["label"].unique())
            if loaded_classes == set(cfg.class_names):
                print(f"[SPLIT] Memuat split yang tersimpan: {splits_path} ({len(df)} citra)")
                return df
        print("[SPLIT] File split tidak sesuai konfigurasi, membuat ulang split...")

    df = _scan_image_records(images_root, cfg.class_names)

    val_test_ratio = cfg.val_ratio + cfg.test_ratio
    train_df, temp_df = train_test_split(
        df,
        test_size=val_test_ratio,
        stratify=df["label_idx"],
        random_state=cfg.seed,
    )
    relative_test_ratio = cfg.test_ratio / val_test_ratio
    val_df, test_df = train_test_split(
        temp_df,
        test_size=relative_test_ratio,
        stratify=temp_df["label_idx"],
        random_state=cfg.seed,
    )

    train_df = train_df.copy()
    val_df = val_df.copy()
    test_df = test_df.copy()
    train_df["split"] = "train"
    val_df["split"] = "val"
    test_df["split"] = "test"

    splits_df = pd.concat([train_df, val_df, test_df], axis=0, ignore_index=True)
    splits_df = splits_df.sort_values(["split", "label_idx", "rel_path"]).reset_index(drop=True)

    cfg.ensure_dirs()
    splits_df.to_csv(splits_path, index=False)

    print(f"[SPLIT] Stratified split disimpan ke: {splits_path}")
    summary = pd.crosstab(splits_df["label"], splits_df["split"])[["train", "val", "test"]]
    print(summary)
    print()
    return splits_df


def get_transforms(cfg: ExperimentConfig) -> Dict[str, transforms.Compose]:
    """Return train (with augmentation) and eval torchvision transforms."""
    train_transform = transforms.Compose(
        [
            transforms.Resize((cfg.image_size, cfg.image_size)),
            transforms.RandomRotation(degrees=cfg.rotation_degrees),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(
                brightness=cfg.brightness_jitter,
                contrast=cfg.contrast_jitter,
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=cfg.imagenet_mean, std=cfg.imagenet_std),
        ]
    )
    eval_transform = transforms.Compose(
        [
            transforms.Resize((cfg.image_size, cfg.image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=cfg.imagenet_mean, std=cfg.imagenet_std),
        ]
    )
    return {"train": train_transform, "val": eval_transform, "test": eval_transform}


class PaddyLeafDataset(Dataset):
    """PyTorch Dataset for Paddy Doctor leaf images using splits DataFrame."""

    def __init__(
        self,
        df: pd.DataFrame,
        images_root: Path,
        transform: transforms.Compose | None = None,
        return_path: bool = False,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.images_root = Path(images_root)
        self.transform = transform
        self.return_path = return_path

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        rel_path = str(row["rel_path"])
        label_idx = int(row["label_idx"])
        img_path = self.images_root / rel_path

        with Image.open(img_path) as img:
            image = img.convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        if self.return_path:
            return image, label_idx, rel_path
        return image, label_idx


def compute_class_weights(
    splits_df: pd.DataFrame,
    class_names: Sequence[str],
) -> torch.Tensor:
    """Compute inverse-frequency class weights strictly from the training split.

    Formula: w_c = N_train / (K * count_c)
    """
    train_df = splits_df[splits_df["split"] == "train"]
    n_train = len(train_df)
    n_classes = len(class_names)
    counts = np.zeros(n_classes, dtype=np.float64)
    for idx in range(n_classes):
        counts[idx] = int((train_df["label_idx"] == idx).sum())
        if counts[idx] == 0:
            raise ValueError(
                f"Kelas indeks {idx} ('{class_names[idx]}') tidak memiliki sampel pada split train."
            )
    weights = n_train / (n_classes * counts)
    return torch.tensor(weights, dtype=torch.float32)


def _seed_worker(worker_id: int) -> None:
    """Ensure deterministic NumPy and Python RNG state in each DataLoader worker."""
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def build_dataloaders(
    cfg: ExperimentConfig,
    splits_df: pd.DataFrame,
    return_path_eval: bool = False,
) -> Tuple[Dict[str, DataLoader], Path]:
    """Build train, val, and test DataLoaders along with resolved images root."""
    images_root = resolve_images_root(cfg.data_dir, cfg.class_names)
    tfm_map = get_transforms(cfg)
    pin_memory = torch.cuda.is_available()

    generator = torch.Generator()
    generator.manual_seed(cfg.seed)

    loaders: Dict[str, DataLoader] = {}
    for split_name in ("train", "val", "test"):
        split_df = splits_df[splits_df["split"] == split_name].reset_index(drop=True)
        is_train = split_name == "train"
        ds = PaddyLeafDataset(
            df=split_df,
            images_root=images_root,
            transform=tfm_map[split_name],
            return_path=(False if is_train else return_path_eval),
        )
        loaders[split_name] = DataLoader(
            ds,
            batch_size=cfg.batch_size,
            shuffle=is_train,
            num_workers=cfg.num_workers,
            pin_memory=pin_memory,
            worker_init_fn=_seed_worker,
            generator=(generator if is_train else None),
            persistent_workers=(cfg.num_workers > 0),
        )
    return loaders, images_root
