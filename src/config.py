"""Shared configuration, constants, path resolution, and reproducibility helpers."""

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

# Golden Model CNN (Conv1 3x3 valid -> Flatten 32 -> FC1 32->4)
CONV1_OUT_CH: int = 8
CONV1_KERNEL: int = 3
CONV1_OUT_SIZE: int = 2     # 4 - 3 + 1 = 2
FC1_IN_FEATURES: int = CONV1_OUT_CH * CONV1_OUT_SIZE * CONV1_OUT_SIZE  # 32
EXPECTED_PARAMS: int = 212  # 8*1*3*3 + 8 + 32*4 + 4

NUM_CLASSES: int = 4
CIFAR10_CLASS_MAP: dict[int, int] = {
    3: 0,  # Cat
    5: 1,  # Dog
    4: 2,  # Deer
    7: 3,  # Horse
}
CLASS_NAMES: list[str] = ["Cat", "Dog", "Deer", "Horse"]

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
