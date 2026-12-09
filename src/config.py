"""Shared configuration, constants, architecture specs, and reproducibility helpers."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch

# Dynamic project root: works identically on Local (Windows/WSL2) and Google Colab.
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
CHECKPOINT_DIR: Path = PROJECT_ROOT / "checkpoints"
EXPORTS_DIR: Path = PROJECT_ROOT / "exports"
TEST_VECTORS_DIR: Path = EXPORTS_DIR / "test_vectors"
LAYER_DUMPS_DIR: Path = TEST_VECTORS_DIR / "layer_dumps"

# Reproducibility
SEED: int = 42

# Fixed hardware & dataset contract: 4x4 Grayscale, 4-Class CIFAR-10 subset, 0 padding
IMG_SIZE: int = 4
IN_CHANNELS: int = 1
CONV_PADDING: int = 0
DOWNSAMPLE_BLOCK: int = 8   # 32 / 4 = 8
DOWNSAMPLE_SHIFT: int = 6   # sum(8x8 = 64 pixels) >> 6
NUM_CLASSES: int = 4
CIFAR10_CLASS_MAP: dict[int, int] = {
    3: 0,  # Cat
    5: 1,  # Dog
    4: 2,  # Deer
    7: 3,  # Horse
}
CLASS_NAMES: list[str] = ["Cat", "Dog", "Deer", "Horse"]

# 4 best hardware-friendly model architectures for 4x4 Grayscale (0 padding)
MODEL_ARCHS: dict[str, dict[str, object]] = {
    "cnn_pad0": {
        "name": "TinyCNN 3x3 (1->8, pad=0) -> Flatten -> FC",
        "kind": "cnn",
        "kernel_size": 3,
        "l1_out": 8,
        "out_spatial": 2,          # 4 - 3 + 1 = 2
        "fc_in": 8 * 2 * 2,        # 32
        "expected_params": 212,    # 8*1*3*3 + 8 + 32*4 + 4
        "macs": 416,               # 2*2*8*9 + 32*4
    },
    "cnn_wide": {
        "name": "Wide TinyCNN 3x3 (1->16, pad=0) -> Flatten -> FC",
        "kind": "cnn",
        "kernel_size": 3,
        "l1_out": 16,
        "out_spatial": 2,          # 4 - 3 + 1 = 2
        "fc_in": 16 * 2 * 2,       # 64
        "expected_params": 420,    # 16*1*3*3 + 16 + 64*4 + 4
        "macs": 832,               # 2*2*16*9 + 64*4
    },
    "cnn_2x2": {
        "name": "Fine-Spatial CNN 2x2 (1->16, pad=0) -> Flatten -> FC",
        "kind": "cnn",
        "kernel_size": 2,
        "l1_out": 16,
        "out_spatial": 3,          # 4 - 2 + 1 = 3
        "fc_in": 16 * 3 * 3,       # 144
        "expected_params": 660,    # 16*1*2*2 + 16 + 144*4 + 4
        "macs": 1152,              # 3*3*16*4 + 144*4
    },
    "mlp_2layer": {
        "name": "2-Layer MLP (16 -> 32 -> 4)",
        "kind": "mlp",
        "kernel_size": 0,
        "l1_out": 32,
        "out_spatial": 1,
        "fc_in": 32,
        "expected_params": 676,    # 16*32 + 32 + 32*4 + 4
        "macs": 640,               # 16*32 + 32*4
    },
}
DEFAULT_ARCH: str = "cnn_pad0"

# Fixed-point hardware bounds
INT8_MIN: int = -128
INT8_MAX: int = 127
WEIGHT_INT8_MIN: int = -127
WEIGHT_INT8_MAX: int = 127
INT24_MIN: int = -(1 << 23)
INT24_MAX: int = (1 << 23) - 1

# Export settings
NUM_TEST_VECTORS_PER_CLASS: int = 5
TOTAL_TEST_VECTORS: int = NUM_CLASSES * NUM_TEST_VECTORS_PER_CLASS  # 20


def get_arch_spec(arch: str) -> dict[str, object]:
    """Return layer dimensions and parameter budget for one of the 4 supported 4x4 models."""
    if arch not in MODEL_ARCHS:
        raise ValueError(f"Unsupported arch='{arch}'; choose from {list(MODEL_ARCHS)}")
    return MODEL_ARCHS[arch]


def set_seed(seed: int = SEED) -> None:
    """Lock Python, NumPy, and PyTorch random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """Auto-detect CUDA if available, otherwise fall back to CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
