"""Dataset loading and bit-exact hardware-friendly preprocessing for 4-class 4x4 grayscale CNN."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets import CIFAR10

from src.config import (
    CIFAR10_CLASS_MAP,
    CLASS_NAMES,
    DATA_DIR,
    IMG_SIZE,
    SEED,
)

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".ppm", ".pgm"}


def rgb_to_gray_hw(rgb_uint8: np.ndarray) -> np.ndarray:
    """Convert RGB uint8 [0..255] to Grayscale uint8 [0..255] using exact Verilog shift-adds.

    Formula: Y = (R >> 2) + (R >> 4) + (G >> 1) + (G >> 4) + (B >> 3)
    Supports shape (H, W, 3) or (N, H, W, 3).
    """
    arr = np.asarray(rgb_uint8)
    if arr.dtype != np.uint8:
        raise ValueError(f"Expected uint8 RGB input, got {arr.dtype}")
    if arr.shape[-1] != 3:
        raise ValueError(f"Expected last dimension 3 (RGB), got shape {arr.shape}")

    r = arr[..., 0].astype(np.int32)
    g = arr[..., 1].astype(np.int32)
    b = arr[..., 2].astype(np.int32)

    y = (r >> 2) + (r >> 4) + (g >> 1) + (g >> 4) + (b >> 3)
    return y.astype(np.uint8)


def downsample_to_4x4_hw(gray32: np.ndarray) -> np.ndarray:
    """Downsample 32x32 grayscale uint8 to 4x4 uint8 via hardware 8x8 block sum >> 6.

    Supports shape (32, 32) or (N, 32, 32).
    """
    arr = np.asarray(gray32)
    if arr.shape[-2:] != (32, 32):
        raise ValueError(f"Expected 32x32 spatial dims, got {arr.shape}")

    g = arr.astype(np.int32)
    # Reshape (..., 4, 8, 4, 8) and sum 8x8 blocks (64 pixels), then >> 6
    leading = g.shape[:-2]
    blocks = g.reshape(*leading, IMG_SIZE, 8, IMG_SIZE, 8)
    y4 = blocks.sum(axis=(-3, -1)) >> 6
    return y4.astype(np.uint8)


def uint8_to_int8_hw(gray4: np.ndarray) -> np.ndarray:
    """Convert uint8 [0..255] to signed int8 [-128..127] via MSB flip (pixel - 128)."""
    arr = np.asarray(gray4)
    if arr.dtype != np.uint8:
        raise ValueError(f"Expected uint8 input, got {arr.dtype}")
    return (arr.astype(np.int32) - 128).astype(np.int8)


def preprocess_rgb_to_int8(rgb_uint8: np.ndarray) -> np.ndarray:
    """Full hardware-exact preprocessing: RGB 32x32 uint8 -> Grayscale 4x4 signed INT8."""
    gray32 = rgb_to_gray_hw(rgb_uint8)
    gray4 = downsample_to_4x4_hw(gray32)
    return uint8_to_int8_hw(gray4)


def _filter_and_preprocess(dataset: CIFAR10) -> tuple[np.ndarray, np.ndarray]:
    """Filter a torchvision CIFAR10 split to the 4 target classes and preprocess to 4x4 INT8."""
    data = np.asarray(dataset.data, dtype=np.uint8)  # (N, 32, 32, 3)
    targets = np.asarray(dataset.targets, dtype=np.int64)

    mask = np.isin(targets, list(CIFAR10_CLASS_MAP.keys()))
    filtered_rgb = data[mask]
    filtered_targets = targets[mask]

    remapped_labels = np.array(
        [CIFAR10_CLASS_MAP[int(t)] for t in filtered_targets], dtype=np.int64
    )
    x_int8 = preprocess_rgb_to_int8(filtered_rgb)
    return x_int8, remapped_labels


def _load_custom_folder_arrays(custom_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load images from custom_dir/{cat,dog,deer,horse} into 4x4 INT8, labels, and 32x32 RGB."""
    custom_dir = Path(custom_dir)
    if not custom_dir.is_dir():
        raise FileNotFoundError(f"Custom dataset directory not found: {custom_dir}")

    x_int8_list: list[np.ndarray] = []
    rgb32_list: list[np.ndarray] = []
    y_list: list[int] = []

    for cls_id, cls_name in enumerate(CLASS_NAMES):
        cls_dir = custom_dir / cls_name.lower()
        if not cls_dir.is_dir():
            # Fallback to exact-case directory if present
            alt_dir = custom_dir / cls_name
            if alt_dir.is_dir():
                cls_dir = alt_dir
            else:
                raise FileNotFoundError(
                    f"Expected class folder '{cls_name.lower()}' inside {custom_dir}"
                )

        files = sorted(
            p for p in cls_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not files:
            raise ValueError(f"No image files found in {cls_dir}")

        for img_path in files:
            with Image.open(img_path) as im:
                rgb_im = im.convert("RGB")
                w, h = rgb_im.size
                if (w, h) == (IMG_SIZE, IMG_SIZE):
                    arr_4 = np.asarray(rgb_im, dtype=np.uint8)
                    gray_4 = rgb_to_gray_hw(arr_4)
                    x_int8_list.append(uint8_to_int8_hw(gray_4))
                    rgb32 = np.asarray(
                        rgb_im.resize((32, 32), Image.Resampling.NEAREST), dtype=np.uint8
                    )
                    rgb32_list.append(rgb32)
                else:
                    if (w, h) != (32, 32):
                        resample = (
                            Image.Resampling.BOX
                            if (w >= 32 and h >= 32)
                            else Image.Resampling.BILINEAR
                        )
                        rgb_im = rgb_im.resize((32, 32), resample)
                    rgb32 = np.asarray(rgb_im, dtype=np.uint8)
                    x_int8_list.append(preprocess_rgb_to_int8(rgb32))
                    rgb32_list.append(rgb32)
                y_list.append(cls_id)

    return (
        np.stack(x_int8_list, axis=0),
        np.array(y_list, dtype=np.int64),
        np.stack(rgb32_list, axis=0),
    )


def load_cifar4_splits(
    data_dir: Path = DATA_DIR,
    val_ratio: float = 0.1,
    seed: int = SEED,
    custom_dir: Path | None = None,
    test_ratio: float = 0.15,
    download: bool = True,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Load CIFAR-10 (or a custom class-folder dataset) as 4x4 INT8 train/val/test splits."""
    if custom_dir is not None:
        x_all, y_all, _ = _load_custom_folder_arrays(custom_dir)
        x_train_val, x_test, y_train_val, y_test = train_test_split(
            x_all, y_all, test_size=test_ratio, random_state=seed, stratify=y_all
        )
        relative_val = val_ratio / max(1.0 - test_ratio, 1e-6)
        x_train, x_val, y_train, y_val = train_test_split(
            x_train_val,
            y_train_val,
            test_size=relative_val,
            random_state=seed,
            stratify=y_train_val,
        )
        return {
            "train": (x_train, y_train),
            "val": (x_val, y_val),
            "test": (x_test, y_test),
        }

    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    local_batches_exist = (data_dir / "cifar-10-batches-py").is_dir()
    should_download = download and not local_batches_exist

    train_full = CIFAR10(root=str(data_dir), train=True, download=should_download)
    test_full = CIFAR10(root=str(data_dir), train=False, download=should_download)

    x_train_all, y_train_all = _filter_and_preprocess(train_full)
    x_test, y_test = _filter_and_preprocess(test_full)

    x_train, x_val, y_train, y_val = train_test_split(
        x_train_all,
        y_train_all,
        test_size=val_ratio,
        random_state=seed,
        stratify=y_train_all,
    )

    return {
        "train": (x_train, y_train),
        "val": (x_val, y_val),
        "test": (x_test, y_test),
    }


class CIFAR4Dataset(Dataset):
    """PyTorch Dataset backed by precomputed 4x4 INT8 grayscale images."""

    def __init__(
        self,
        x_int8: np.ndarray,
        y: np.ndarray,
        augment: bool = False,
        seed: int = SEED,
    ) -> None:
        if x_int8.ndim != 3 or x_int8.shape[1:] != (IMG_SIZE, IMG_SIZE):
            raise ValueError(f"Expected shape (N, {IMG_SIZE}, {IMG_SIZE}), got {x_int8.shape}")
        self.x_int8 = np.ascontiguousarray(x_int8, dtype=np.int8)
        self.y = np.ascontiguousarray(y, dtype=np.int64)
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        img = self.x_int8[idx]  # (4, 4) int8
        if self.augment and self.rng.random() < 0.5:
            img = img[:, ::-1]

        # Scale INT8 [-128, 127] by 1/128 (S_in = 2^-7) for PyTorch training
        img_float = np.ascontiguousarray(img, dtype=np.float32) / 128.0
        tensor = torch.from_numpy(img_float).unsqueeze(0)  # (1, 4, 4)
        label = torch.tensor(int(self.y[idx]), dtype=torch.long)
        return tensor, label


def get_dataloaders(
    batch_size: int = 128,
    val_ratio: float = 0.1,
    seed: int = SEED,
    data_dir: Path = DATA_DIR,
    custom_dir: Path | None = None,
    download: bool = True,
) -> tuple[DataLoader, DataLoader, DataLoader, dict[str, tuple[np.ndarray, np.ndarray]]]:
    """Create train, val, and test DataLoaders plus raw (X_int8, y) splits."""
    splits = load_cifar4_splits(
        data_dir=data_dir,
        val_ratio=val_ratio,
        seed=seed,
        custom_dir=custom_dir,
        download=download,
    )
    x_train, y_train = splits["train"]
    x_val, y_val = splits["val"]
    x_test, y_test = splits["test"]

    train_ds = CIFAR4Dataset(x_train, y_train, augment=True, seed=seed)
    val_ds = CIFAR4Dataset(x_val, y_val, augment=False, seed=seed)
    test_ds = CIFAR4Dataset(x_test, y_test, augment=False, seed=seed)

    g = torch.Generator()
    g.manual_seed(seed)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, generator=g, num_workers=0
    )
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    return train_loader, val_loader, test_loader, splits


def int8_to_float_tensor(x_int8: np.ndarray, device: torch.device | None = None) -> torch.Tensor:
    """Convert (N, 4, 4) INT8 array to (N, 1, 4, 4) float32 tensor scaled by 1/128."""
    arr = np.ascontiguousarray(x_int8, dtype=np.float32) / 128.0
    t = torch.from_numpy(arr).unsqueeze(1)
    if device is not None:
        t = t.to(device)
    return t


def get_balanced_test_subset(
    x_test: np.ndarray,
    y_test: np.ndarray,
    per_class: int = 5,
    num_classes: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Select deterministic balanced subset (per_class images per class, ordered by class)."""
    chosen_indices: list[int] = []
    for cls_id in range(num_classes):
        cls_indices = np.where(y_test == cls_id)[0][:per_class]
        if len(cls_indices) < per_class:
            raise ValueError(f"Class {cls_id} has only {len(cls_indices)} samples (< {per_class})")
        chosen_indices.extend(cls_indices.tolist())

    idx_arr = np.array(chosen_indices, dtype=np.int64)
    return x_test[idx_arr], y_test[idx_arr], idx_arr


def _dataset_summary(splits: dict[str, tuple[np.ndarray, np.ndarray]]) -> dict[str, Any]:
    """Return sample counts per split for diagnostics."""
    return {k: int(len(v[1])) for k, v in splits.items()}


def load_cifar4_test_rgb(
    data_dir: Path = DATA_DIR,
    custom_dir: Path | None = None,
    seed: int = SEED,
    test_ratio: float = 0.15,
    download: bool = True,
) -> np.ndarray:
    """Return 32x32 RGB uint8 images aligned with the 4-class test split."""
    if custom_dir is not None:
        _, y_all, rgb_all = _load_custom_folder_arrays(custom_dir)
        _, rgb_test, _, _ = train_test_split(
            rgb_all, y_all, test_size=test_ratio, random_state=seed, stratify=y_all
        )
        return np.ascontiguousarray(rgb_test, dtype=np.uint8)

    data_dir = Path(data_dir)
    local_batches_exist = (data_dir / "cifar-10-batches-py").is_dir()
    should_download = download and not local_batches_exist
    test_full = CIFAR10(root=str(data_dir), train=False, download=should_download)
    data = np.asarray(test_full.data, dtype=np.uint8)
    targets = np.asarray(test_full.targets, dtype=np.int64)
    mask = np.isin(targets, list(CIFAR10_CLASS_MAP.keys()))
    return np.ascontiguousarray(data[mask], dtype=np.uint8)
