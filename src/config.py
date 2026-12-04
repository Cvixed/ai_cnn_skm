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

# Dataset & hardware contract (4x4 Grayscale 4-class subset)
IMG_SIZE: int = 4
CONV_PADDING: int = 1
NUM_CLASSES: int = 4
CIFAR10_CLASS_MAP: dict[int, int] = {
    3: 0,  # Cat
    5: 1,  # Dog
    4: 2,  # Deer
    7: 3,  # Horse
}
CLASS_NAMES: list[str] = ["Cat", "Dog", "Deer", "Horse"]

# Fixed-point hardware bounds & shifts
GAP_SHIFT: int = 2  # Sum of 4 (2x2) pixels >> 2 (exact / 4)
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
