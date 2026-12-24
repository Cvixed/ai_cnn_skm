"""Isolated 4x4 Grayscale benchmarking core for icon/silhouette/sketch/animal datasets.

Imports TinyCNN / quantize / GoldenCNN read-only from the main repo without modifying
any existing files in src/ or rtl/.
"""

from __future__ import annotations

import copy
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from torch.utils.data import DataLoader, Dataset

_MAIN_ROOT = Path(__file__).resolve().parents[2]
if str(_MAIN_ROOT) not in sys.path:
    sys.path.insert(0, str(_MAIN_ROOT))

from src.config import CLASS_NAMES, IMG_SIZE, SEED, get_device, set_seed
from src.dataset import int8_to_float_tensor, preprocess_rgb_to_int8, uint8_to_int8_hw
from src.model import TinyCNN, fold_batchnorm
from src.quantize import quantize_and_calibrate


def load_image_canonical(path: Path) -> np.ndarray:
    """Load an image into canonical uint8 foreground-bright grayscale (H, W) [0..255].

    Rules:
    1. If image has transparency (RGBA with transparent corners), extract foreground
       intensity / alpha mask onto a black canvas so object=bright, bg=0.
    2. Otherwise convert to grayscale. Check border/corner median luminance:
       if background is light (>127), invert so ink/silhouette strokes become bright.
    """
    with Image.open(path) as im:
        im_rgba = im.convert("RGBA")
        arr = np.asarray(im_rgba, dtype=np.uint8)

    r, g, b, a = arr[..., 0], arr[..., 1], arr[..., 2], arr[..., 3]
    # Check if alpha channel actually separates foreground from background
    h, w = a.shape
    border_alpha = np.concatenate([a[0, :], a[-1, :], a[:, 0], a[:, -1]])
    if np.median(border_alpha) < 50 and np.max(a) > 200:
        # Use alpha mask directly weighted slightly by inverted luminance for detail
        gray = (0.299 * r + 0.587 * g + 0.114 * b).astype(np.float32)
        # Ensure interior dark details still have high alpha silhouette presence
        fg = (a.astype(np.float32) / 255.0) * (128.0 + 0.5 * gray)
        fg = np.clip(fg, 0, 255).astype(np.uint8)
        return fg

    gray = cv2.cvtColor(arr[..., :3], cv2.COLOR_RGB2GRAY)
    border_vals = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    if float(np.median(border_vals)) > 127.0:
        gray = 255 - gray
    return gray


def tight_crop_square(gray_fg: np.ndarray, pad_frac: float = 0.08, thresh: int = 24) -> np.ndarray:
    """Tightly crop around bright foreground pixels and pad to centered square."""
    ys, xs = np.where(gray_fg > thresh)
    if len(ys) == 0 or len(xs) == 0:
        # Fallback: pad existing image to square
        h, w = gray_fg.shape
        side = max(h, w)
        canvas = np.zeros((side, side), dtype=np.uint8)
        y0, x0 = (side - h) // 2, (side - w) // 2
        canvas[y0 : y0 + h, x0 : x0 + w] = gray_fg
        return canvas

    y_min, y_max = int(ys.min()), int(ys.max())
    x_min, x_max = int(xs.min()), int(xs.max())
    cropped = gray_fg[y_min : y_max + 1, x_min : x_max + 1]
    ch, cw = cropped.shape
    side = int(round(max(ch, cw) * (1.0 + 2.0 * pad_frac)))
    side = max(side, IMG_SIZE)
    canvas = np.zeros((side, side), dtype=np.uint8)
    y0 = (side - ch) // 2
    x0 = (side - cw) // 2
    canvas[y0 : y0 + ch, x0 : x0 + cw] = cropped
    return canvas


def sketch_to_filled_silhouette(gray_fg: np.ndarray) -> np.ndarray:
    """Thicken thin sketch strokes and fill enclosed/semi-enclosed body contours."""
    sq = tight_crop_square(gray_fg, pad_frac=0.08, thresh=20)
    resized = cv2.resize(sq, (96, 96), interpolation=cv2.INTER_AREA)
    _, bin_img = cv2.threshold(resized, 25, 255, cv2.THRESH_BINARY)
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    closed = cv2.morphologyEx(bin_img, cv2.MORPH_CLOSE, k_close, iterations=2)
    # Fill external contours to turn outline sketches into solid silhouettes
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(closed)
    if contours:
        cv2.drawContours(filled, contours, -1, 255, thickness=cv2.FILLED)
    else:
        filled = closed
    return np.maximum(filled, closed)


def to_4x4_int8(img_square_u8: np.ndarray) -> np.ndarray:
    """Resize canonical square uint8 [0..255] to 4x4 INT8 [-128..127]."""
    # Contrast stretch foreground inside [0..255] if non-empty
    mx = int(img_square_u8.max())
    if mx > 0 and mx < 250:
        scaled = np.clip(img_square_u8.astype(np.float32) * (255.0 / mx), 0, 255).astype(np.uint8)
    else:
        scaled = img_square_u8
    resized = cv2.resize(scaled, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    return uint8_to_int8_hw(resized)


def photo_to_silhouette_mask(path: Path) -> np.ndarray:
    """Extract clean foreground silhouette from an animal photo using GrabCut + edges."""
    with Image.open(path) as im:
        rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
    h, w = rgb.shape[:2]
    # Resize max dim to 160 for fast GrabCut
    scale = 160.0 / max(h, w)
    if scale < 1.0:
        rgb = cv2.resize(rgb, (max(8, int(w * scale)), max(8, int(h * scale))), interpolation=cv2.INTER_AREA)
    rh, rw = rgb.shape[:2]
    mask = np.zeros((rh, rw), np.uint8)
    rect = (max(1, int(rw * 0.08)), max(1, int(rh * 0.08)), max(2, int(rw * 0.84)), max(2, int(rh * 0.84)))
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(rgb, mask, rect, bgd_model, fgd_model, 3, cv2.GC_INIT_WITH_RECT)
        fg_mask = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    except Exception:
        fg_mask = np.zeros((rh, rw), np.uint8)

    fg_ratio = float(np.mean(fg_mask > 0))
    if fg_ratio < 0.05 or fg_ratio > 0.90:
        # Fallback to Otsu / Sobel magnitude silhouette
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.sqrt(gx * gx + gy * gy)
        mag = np.clip(mag / (mag.max() + 1e-6) * 255.0, 0, 255).astype(np.uint8)
        return mag
    return fg_mask


def photo_to_raw_4x4_int8(path: Path) -> np.ndarray:
    """Exact hardware-style raw RGB->Gray->4x4 INT8 pipeline without segmentation."""
    with Image.open(path) as im:
        rgb = im.convert("RGB").resize((32, 32), Image.Resampling.BOX)
        arr = np.asarray(rgb, dtype=np.uint8)
    return preprocess_rgb_to_int8(arr)


def augment_square_u8(img: np.ndarray, rng: np.random.Generator, count: int) -> list[np.ndarray]:
    """Create controlled geometric variations of a canonical square foreground image."""
    h, w = img.shape
    out: list[np.ndarray] = []
    for i in range(count):
        cur = img.copy()
        if i % 2 == 1 or rng.random() < 0.5:
            cur = cv2.flip(cur, 1)
        angle = float(rng.uniform(-12.0, 12.0))
        scale = float(rng.uniform(0.90, 1.08))
        tx = float(rng.uniform(-0.06 * w, 0.06 * w))
        ty = float(rng.uniform(-0.06 * h, 0.06 * h))
        mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
        mat[0, 2] += tx
        mat[1, 2] += ty
        cur = cv2.warpAffine(cur, mat, (w, h), flags=cv2.INTER_AREA, borderValue=0)
        # Occasional slight dilation/erosion to simulate stroke thickness variation
        r = rng.random()
        if r < 0.25:
            k = np.ones((3, 3), np.uint8)
            cur = cv2.dilate(cur, k, iterations=1)
        elif r < 0.45:
            k = np.ones((3, 3), np.uint8)
            cur = cv2.erode(cur, k, iterations=1)
        out.append(tight_crop_square(cur))
    return out


class ArrayInt8Dataset(Dataset):
    def __init__(self, x_int8: np.ndarray, y: np.ndarray) -> None:
        self.x = int8_to_float_tensor(x_int8)
        self.y = torch.from_numpy(y.astype(np.int64))

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.x[idx], self.y[idx]


@dataclass
class EvalSummary:
    dataset_name: str
    raw_counts: dict[str, int]
    split_counts: dict[str, int]
    train_acc_fp32: float
    val_acc_fp32: float
    test_acc_fp32: float
    test_acc_int8: float
    overfit_gap: float
    shift_conv1: int
    confusion_matrix_int8: list[list[int]]
    notes: str = ""


def train_and_eval_4x4(
    x_train_int8: np.ndarray,
    y_train: np.ndarray,
    x_val_int8: np.ndarray,
    y_val: np.ndarray,
    x_test_int8: np.ndarray,
    y_test: np.ndarray,
    dataset_name: str,
    raw_counts: dict[str, int],
    epochs: int = 80,
    batch_size: int = 32,
    lr: float = 5e-3,
    weight_decay: float = 1e-4,
    seed: int = SEED,
    notes: str = "",
) -> EvalSummary:
    """Train TinyCNN(pad=0), check overfitting gap, quantize to INT8 GoldenCNN, eval test."""
    set_seed(seed)
    device = get_device()
    bs = max(4, min(batch_size, len(y_train)))
    train_loader = DataLoader(ArrayInt8Dataset(x_train_int8, y_train), batch_size=bs, shuffle=True)

    model = TinyCNN(use_bn=True).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()

    x_tr_t = int8_to_float_tensor(x_train_int8).to(device)
    y_tr_t = torch.from_numpy(y_train.astype(np.int64)).to(device)
    x_va_t = int8_to_float_tensor(x_val_int8).to(device)
    y_va_t = torch.from_numpy(y_val.astype(np.int64)).to(device)
    x_te_t = int8_to_float_tensor(x_test_int8).to(device)
    y_te_t = torch.from_numpy(y_test.astype(np.int64)).to(device)

    best_val = -1.0
    best_state = copy.deepcopy(model.state_dict())
    best_train_at_best = 0.0

    for _ in range(epochs):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            tr_acc = float((model(x_tr_t).argmax(dim=1) == y_tr_t).float().mean().item())
            va_acc = float((model(x_va_t).argmax(dim=1) == y_va_t).float().mean().item())
        if va_acc >= best_val:
            best_val = va_acc
            best_state = copy.deepcopy(model.state_dict())
            best_train_at_best = tr_acc

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        te_acc_fp32 = float((model(x_te_t).argmax(dim=1) == y_te_t).float().mean().item())

    q_data = quantize_and_calibrate(model, x_val_int8, y_val, shift_search_radius=3)
    res_test = q_data.golden.forward_batch(x_test_int8)
    preds_int8 = res_test["preds"]
    te_acc_int8 = float(np.mean(preds_int8 == y_test))

    cm = np.zeros((len(CLASS_NAMES), len(CLASS_NAMES)), dtype=int)
    for t, p in zip(y_test, preds_int8):
        cm[int(t), int(p)] += 1

    return EvalSummary(
        dataset_name=dataset_name,
        raw_counts=raw_counts,
        split_counts={"train": len(y_train), "val": len(y_val), "test": len(y_test)},
        train_acc_fp32=best_train_at_best,
        val_acc_fp32=best_val,
        test_acc_fp32=te_acc_fp32,
        test_acc_int8=te_acc_int8,
        overfit_gap=best_train_at_best - best_val,
        shift_conv1=q_data.shifts["conv1"],
        confusion_matrix_int8=cm.tolist(),
        notes=notes,
    )
