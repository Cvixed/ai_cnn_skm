"""Systematic 12-CNN architecture search for 4x4 Grayscale icons/silhouettes (FP32 + INT8)."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, StratifiedShuffleSplit
from torch.utils.data import DataLoader

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from benchmark_core import (
    ArrayInt8Dataset,
    augment_square_u8,
    load_image_canonical,
    tight_crop_square,
    to_4x4_int8,
)

_MAIN_ROOT = _HERE.parents[1]
if str(_MAIN_ROOT) not in sys.path:
    sys.path.insert(0, str(_MAIN_ROOT))

from src.config import CLASS_NAMES, INT8_MAX, INT24_MAX, INT24_MIN, SEED, WEIGHT_INT8_MAX, WEIGHT_INT8_MIN, get_device, set_seed
from src.dataset import IMAGE_EXTENSIONS, int8_to_float_tensor

DATASETS_DIR = _HERE.parent / "datasets"
RESULTS_DIR = _HERE.parent / "results"


# ---------------------------------------------------------------------------
# Generic BN Folding & Pure-Integer INT8 Emulator for arbitrary Tiny CNNs
# ---------------------------------------------------------------------------
def _fold_conv_bn_pair(conv: nn.Conv2d, bn: nn.Module) -> tuple[np.ndarray, np.ndarray]:
    w = conv.weight.detach().cpu().numpy().astype(np.float64)
    b = conv.bias.detach().cpu().numpy().astype(np.float64) if conv.bias is not None else np.zeros(conv.out_channels)
    if isinstance(bn, nn.BatchNorm2d):
        gamma = bn.weight.detach().cpu().numpy().astype(np.float64)
        beta = bn.bias.detach().cpu().numpy().astype(np.float64)
        mean = bn.running_mean.detach().cpu().numpy().astype(np.float64)
        var = bn.running_var.detach().cpu().numpy().astype(np.float64)
        inv_std = gamma / np.sqrt(var + bn.eps)
        w = w * inv_std.reshape(-1, 1, 1, 1)
        b = beta + (b - mean) * inv_std
    return w, b


def _fold_lin_bn_pair(lin: nn.Linear, bn: nn.Module | None) -> tuple[np.ndarray, np.ndarray]:
    w = lin.weight.detach().cpu().numpy().astype(np.float64)
    b = lin.bias.detach().cpu().numpy().astype(np.float64) if lin.bias is not None else np.zeros(lin.out_features)
    if isinstance(bn, nn.BatchNorm1d):
        gamma = bn.weight.detach().cpu().numpy().astype(np.float64)
        beta = bn.bias.detach().cpu().numpy().astype(np.float64)
        mean = bn.running_mean.detach().cpu().numpy().astype(np.float64)
        var = bn.running_var.detach().cpu().numpy().astype(np.float64)
        inv_std = gamma / np.sqrt(var + bn.eps)
        w = w * inv_std.reshape(-1, 1)
        b = beta + (b - mean) * inv_std
    return w, b


def _quantize_sym_int8(w_f64: np.ndarray) -> tuple[np.ndarray, float]:
    max_abs = float(np.max(np.abs(w_f64)))
    scale = (max_abs / WEIGHT_INT8_MAX) if max_abs > 1e-12 else 1.0
    q = np.clip(np.rint(w_f64 / scale), WEIGHT_INT8_MIN, WEIGHT_INT8_MAX).astype(np.int8)
    return q, scale


def _quantize_b_int24(b_f64: np.ndarray, acc_scale: float) -> np.ndarray:
    q = np.clip(np.rint(b_f64 / max(acc_scale, 1e-12)), INT24_MIN, INT24_MAX).astype(np.int32)
    return q


def _int_conv2d(x_i8: np.ndarray, w_i8: np.ndarray, b_i32: np.ndarray, padding: int, shift: int) -> np.ndarray:
    """Bit-exact batch integer Conv2d -> INT24 clamp -> ReLU -> arithmetic >> shift -> INT8 [0..127]."""
    n, c_in, h_in, w_in = x_i8.shape
    c_out, _, kh, kw = w_i8.shape
    if padding > 0:
        x_pad = np.pad(x_i8, ((0, 0), (0, 0), (padding, padding), (padding, padding)), mode="constant", constant_values=0)
    else:
        x_pad = x_i8
    h_out = h_in + 2 * padding - kh + 1
    w_out = w_in + 2 * padding - kw + 1

    # (N, c_in, h_out, w_out, kh, kw)
    windows = np.lib.stride_tricks.sliding_window_view(x_pad, (kh, kw), axis=(2, 3))
    acc = np.einsum("nchwkl,ockl->nohw", windows.astype(np.int64), w_i8.astype(np.int64), optimize=True)
    acc = acc + b_i32.astype(np.int64).reshape(1, c_out, 1, 1)
    acc = np.clip(acc, INT24_MIN, INT24_MAX)
    relu_pos = np.maximum(acc, 0) >> shift
    return np.clip(relu_pos, 0, INT8_MAX).astype(np.int8)


def _int_maxpool2d(x_i8: np.ndarray, k: int = 2) -> np.ndarray:
    n, c, h, w = x_i8.shape
    return x_i8.reshape(n, c, h // k, k, w // k, k).max(axis=(3, 5))


def _int_linear(x_i8: np.ndarray, w_i8: np.ndarray, b_i32: np.ndarray, relu_shift: int | None = None) -> np.ndarray:
    acc = x_i8.astype(np.int64) @ w_i8.astype(np.int64).T + b_i32.astype(np.int64).reshape(1, -1)
    acc = np.clip(acc, INT24_MIN, INT24_MAX)
    if relu_shift is None:
        return acc.astype(np.int32)
    return np.clip(np.maximum(acc, 0) >> relu_shift, 0, INT8_MAX).astype(np.int8)


# ---------------------------------------------------------------------------
# 12 Hardware-Friendly 4x4 CNN Candidate Architectures
# ---------------------------------------------------------------------------
class Base4x4CNN(nn.Module):
    """Base interface exposing layer specs for generic INT8 calibration."""
    def evaluate_int8_dataset(self, x_val_i8: np.ndarray, y_val: np.ndarray, x_test_i8: np.ndarray, y_test: np.ndarray) -> float:
        raise NotImplementedError


class SingleConvHeadCNN(Base4x4CNN):
    """Single Conv2d -> BN -> ReLU -> optional MaxPool -> Flatten -> Linear(->4)."""
    def __init__(self, out_ch: int, kernel: int, padding: int, use_pool: bool, dropout: float = 0.0) -> None:
        super().__init__()
        self.padding = padding
        self.use_pool = use_pool
        self.conv1 = nn.Conv2d(1, out_ch, kernel_size=kernel, padding=padding, bias=True)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        spatial = (4 + 2 * padding - kernel + 1)
        if use_pool:
            spatial = spatial // 2
        self.fc1 = nn.Linear(out_ch * spatial * spatial, 4, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.bn1(self.conv1(x)))
        if self.use_pool:
            h = F.max_pool2d(h, 2)
        return self.fc1(self.drop(h.flatten(1)))

    def evaluate_int8_dataset(self, x_val_i8: np.ndarray, y_val: np.ndarray, x_test_i8: np.ndarray, y_test: np.ndarray) -> float:
        self.eval()
        s_in = 1.0 / 128.0
        w1_f, b1_f = _fold_conv_bn_pair(self.conv1, self.bn1)
        w1_q, s_w1 = _quantize_sym_int8(w1_f)
        s_acc1 = s_in * s_w1
        b1_q = _quantize_b_int24(b1_f, s_acc1)

        wfc_f, bfc_f = _fold_lin_bn_pair(self.fc1, None)
        wfc_q, s_wfc = _quantize_sym_int8(wfc_f)

        with torch.no_grad():
            xt = int8_to_float_tensor(x_val_i8).cpu()
            c1 = F.relu(F.conv2d(xt, torch.from_numpy(w1_f).float(), torch.from_numpy(b1_f).float(), padding=self.padding))
            c1_max = float(np.quantile(c1.numpy(), 0.9995))
            s_a1_est = max(c1_max / 127.0, 1e-6)
            s1_est = max(0, min(20, int(round(np.log2(max(s_a1_est / max(s_acc1, 1e-12), 1e-12))))))

        x_v = x_val_i8[:, np.newaxis, :, :]
        x_t = x_test_i8[:, np.newaxis, :, :]
        best_val = -1.0
        best_shift = s1_est
        for s1 in range(max(0, s1_est - 3), s1_est + 4):
            a1 = _int_conv2d(x_v, w1_q, b1_q, self.padding, s1)
            if self.use_pool:
                a1 = _int_maxpool2d(a1, 2)
            s_a1 = (2**s1) * s_acc1
            bfc_q = _quantize_b_int24(bfc_f, s_a1 * s_wfc)
            logits = _int_linear(a1.reshape(len(a1), -1), wfc_q, bfc_q)
            acc = float(np.mean(logits.argmax(1) == y_val))
            if acc - abs(s1 - s1_est) * 1e-6 > best_val:
                best_val = acc - abs(s1 - s1_est) * 1e-6
                best_shift = s1

        a1_t = _int_conv2d(x_t, w1_q, b1_q, self.padding, best_shift)
        if self.use_pool:
            a1_t = _int_maxpool2d(a1_t, 2)
        s_a1 = (2**best_shift) * s_acc1
        bfc_q = _quantize_b_int24(bfc_f, s_a1 * s_wfc)
        logits_t = _int_linear(a1_t.reshape(len(a1_t), -1), wfc_q, bfc_q)
        return float(np.mean(logits_t.argmax(1) == y_test))


class TwoLayerConvCNN(Base4x4CNN):
    """Conv1 -> BN -> ReLU -> Conv2 -> BN -> ReLU -> Flatten -> Linear(->4)."""
    def __init__(self, ch1: int, k1: int, p1: int, ch2: int, k2: int, p2: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.p1, self.p2 = p1, p2
        self.conv1 = nn.Conv2d(1, ch1, kernel_size=k1, padding=p1, bias=True)
        self.bn1 = nn.BatchNorm2d(ch1)
        self.conv2 = nn.Conv2d(ch1, ch2, kernel_size=k2, padding=p2, bias=True)
        self.bn2 = nn.BatchNorm2d(ch2)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        s1 = 4 + 2 * p1 - k1 + 1
        s2 = s1 + 2 * p2 - k2 + 1
        self.fc1 = nn.Linear(ch2 * s2 * s2, 4, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.bn1(self.conv1(x)))
        h = F.relu(self.bn2(self.conv2(h)))
        return self.fc1(self.drop(h.flatten(1)))

    def evaluate_int8_dataset(self, x_val_i8: np.ndarray, y_val: np.ndarray, x_test_i8: np.ndarray, y_test: np.ndarray) -> float:
        self.eval()
        s_in = 1.0 / 128.0
        w1_f, b1_f = _fold_conv_bn_pair(self.conv1, self.bn1)
        w2_f, b2_f = _fold_conv_bn_pair(self.conv2, self.bn2)
        wfc_f, bfc_f = _fold_lin_bn_pair(self.fc1, None)

        w1_q, s_w1 = _quantize_sym_int8(w1_f)
        w2_q, s_w2 = _quantize_sym_int8(w2_f)
        wfc_q, s_wfc = _quantize_sym_int8(wfc_f)
        s_acc1 = s_in * s_w1
        b1_q = _quantize_b_int24(b1_f, s_acc1)

        with torch.no_grad():
            xt = int8_to_float_tensor(x_val_i8).cpu()
            c1 = F.relu(F.conv2d(xt, torch.from_numpy(w1_f).float(), torch.from_numpy(b1_f).float(), padding=self.p1))
            c2 = F.relu(F.conv2d(c1, torch.from_numpy(w2_f).float(), torch.from_numpy(b2_f).float(), padding=self.p2))
            s1_est = max(0, min(20, int(round(np.log2(max(float(np.quantile(c1.numpy(), 0.9995)) / 127.0 / max(s_acc1, 1e-12), 1e-12))))))
            s_a1_est = (2**s1_est) * s_acc1
            s2_est = max(0, min(20, int(round(np.log2(max(float(np.quantile(c2.numpy(), 0.9995)) / 127.0 / max(s_a1_est * s_w2, 1e-12), 1e-12))))))

        x_v = x_val_i8[:, np.newaxis, :, :]
        x_t = x_test_i8[:, np.newaxis, :, :]
        best_val = -1.0
        best_pair = (s1_est, s2_est)
        for s1 in range(max(0, s1_est - 2), s1_est + 3):
            a1 = _int_conv2d(x_v, w1_q, b1_q, self.p1, s1)
            s_a1 = (2**s1) * s_acc1
            s_acc2 = s_a1 * s_w2
            b2_q = _quantize_b_int24(b2_f, s_acc2)
            for s2 in range(max(0, s2_est - 2), s2_est + 3):
                a2 = _int_conv2d(a1, w2_q, b2_q, self.p2, s2)
                s_a2 = (2**s2) * s_acc2
                bfc_q = _quantize_b_int24(bfc_f, s_a2 * s_wfc)
                logits = _int_linear(a2.reshape(len(a2), -1), wfc_q, bfc_q)
                acc = float(np.mean(logits.argmax(1) == y_val))
                score = acc - (abs(s1 - s1_est) + abs(s2 - s2_est)) * 1e-6
                if score > best_val:
                    best_val = score
                    best_pair = (s1, s2)

        s1, s2 = best_pair
        a1_t = _int_conv2d(x_t, w1_q, b1_q, self.p1, s1)
        s_a1 = (2**s1) * s_acc1
        s_acc2 = s_a1 * s_w2
        b2_q = _quantize_b_int24(b2_f, s_acc2)
        a2_t = _int_conv2d(a1_t, w2_q, b2_q, self.p2, s2)
        s_a2 = (2**s2) * s_acc2
        bfc_q = _quantize_b_int24(bfc_f, s_a2 * s_wfc)
        logits_t = _int_linear(a2_t.reshape(len(a2_t), -1), wfc_q, bfc_q)
        return float(np.mean(logits_t.argmax(1) == y_test))


class MultiScale3x3And2x2CNN(Base4x4CNN):
    """Parallel Conv3x3(1->ch, p=0) [2x2xch] + Conv2x2(1->ch, p=0) [3x3xch] -> FC(->4)."""
    def __init__(self, ch: int = 8, dropout: float = 0.1) -> None:
        super().__init__()
        self.conv3 = nn.Conv2d(1, ch, kernel_size=3, padding=0, bias=True)
        self.bn3 = nn.BatchNorm2d(ch)
        self.conv2 = nn.Conv2d(1, ch, kernel_size=2, padding=0, bias=True)
        self.bn2 = nn.BatchNorm2d(ch)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.fc1 = nn.Linear(ch * 4 + ch * 9, 4, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f3 = F.relu(self.bn3(self.conv3(x))).flatten(1)
        f2 = F.relu(self.bn2(self.conv2(x))).flatten(1)
        return self.fc1(self.drop(torch.cat([f3, f2], dim=1)))

    def evaluate_int8_dataset(self, x_val_i8: np.ndarray, y_val: np.ndarray, x_test_i8: np.ndarray, y_test: np.ndarray) -> float:
        self.eval()
        s_in = 1.0 / 128.0
        w3_f, b3_f = _fold_conv_bn_pair(self.conv3, self.bn3)
        w2_f, b2_f = _fold_conv_bn_pair(self.conv2, self.bn2)
        wfc_f, bfc_f = _fold_lin_bn_pair(self.fc1, None)

        w3_q, s_w3 = _quantize_sym_int8(w3_f)
        w2_q, s_w2 = _quantize_sym_int8(w2_f)
        wfc_q, s_wfc = _quantize_sym_int8(wfc_f)
        s_acc3, s_acc2 = s_in * s_w3, s_in * s_w2
        b3_q = _quantize_b_int24(b3_f, s_acc3)
        b2_q = _quantize_b_int24(b2_f, s_acc2)

        with torch.no_grad():
            xt = int8_to_float_tensor(x_val_i8).cpu()
            c3 = F.relu(F.conv2d(xt, torch.from_numpy(w3_f).float(), torch.from_numpy(b3_f).float()))
            c2 = F.relu(F.conv2d(xt, torch.from_numpy(w2_f).float(), torch.from_numpy(b2_f).float()))
            c_max = max(float(np.quantile(c3.numpy(), 0.9995)), float(np.quantile(c2.numpy(), 0.9995)), 1e-4)
            s_shared_target = c_max / 127.0
            s3_est = max(0, min(20, int(round(np.log2(max(s_shared_target / max(s_acc3, 1e-12), 1e-12))))))
            s2_est = max(0, min(20, int(round(np.log2(max(s_shared_target / max(s_acc2, 1e-12), 1e-12))))))

        x_v = x_val_i8[:, np.newaxis, :, :]
        x_t = x_test_i8[:, np.newaxis, :, :]
        best_val = -1.0
        best_pair = (s3_est, s2_est)
        for s3 in range(max(0, s3_est - 2), s3_est + 3):
            a3 = _int_conv2d(x_v, w3_q, b3_q, 0, s3).reshape(len(x_v), -1)
            for s2 in range(max(0, s2_est - 2), s2_est + 3):
                a2 = _int_conv2d(x_v, w2_q, b2_q, 0, s2).reshape(len(x_v), -1)
                # Use average act scale for FC bias quantization
                s_a = 0.5 * ((2**s3) * s_acc3 + (2**s2) * s_acc2)
                bfc_q = _quantize_b_int24(bfc_f, s_a * s_wfc)
                logits = _int_linear(np.concatenate([a3, a2], axis=1), wfc_q, bfc_q)
                acc = float(np.mean(logits.argmax(1) == y_val))
                if acc > best_val:
                    best_val = acc
                    best_pair = (s3, s2)

        s3, s2 = best_pair
        a3_t = _int_conv2d(x_t, w3_q, b3_q, 0, s3).reshape(len(x_t), -1)
        a2_t = _int_conv2d(x_t, w2_q, b2_q, 0, s2).reshape(len(x_t), -1)
        s_a = 0.5 * ((2**s3) * s_acc3 + (2**s2) * s_acc2)
        bfc_q = _quantize_b_int24(bfc_f, s_a * s_wfc)
        logits_t = _int_linear(np.concatenate([a3_t, a2_t], axis=1), wfc_q, bfc_q)
        return float(np.mean(logits_t.argmax(1) == y_test))


class ConvHiddenFCCNN(Base4x4CNN):
    """Conv2d -> BN -> ReLU -> Flatten -> FC(->hid) -> BN -> ReLU -> FC(hid->4)."""
    def __init__(self, out_ch: int, kernel: int, padding: int, hid: int, use_pool: bool = False, dropout: float = 0.1) -> None:
        super().__init__()
        self.padding = padding
        self.use_pool = use_pool
        self.conv1 = nn.Conv2d(1, out_ch, kernel_size=kernel, padding=padding, bias=True)
        self.bn1 = nn.BatchNorm2d(out_ch)
        spatial = 4 + 2 * padding - kernel + 1
        if use_pool:
            spatial //= 2
        self.fc1 = nn.Linear(out_ch * spatial * spatial, hid, bias=True)
        self.bn_fc1 = nn.BatchNorm1d(hid)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.fc2 = nn.Linear(hid, 4, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.bn1(self.conv1(x)))
        if self.use_pool:
            h = F.max_pool2d(h, 2)
        h = F.relu(self.bn_fc1(self.fc1(h.flatten(1))))
        return self.fc2(self.drop(h))

    def evaluate_int8_dataset(self, x_val_i8: np.ndarray, y_val: np.ndarray, x_test_i8: np.ndarray, y_test: np.ndarray) -> float:
        self.eval()
        s_in = 1.0 / 128.0
        w1_f, b1_f = _fold_conv_bn_pair(self.conv1, self.bn1)
        wfc1_f, bfc1_f = _fold_lin_bn_pair(self.fc1, self.bn_fc1)
        wfc2_f, bfc2_f = _fold_lin_bn_pair(self.fc2, None)

        w1_q, s_w1 = _quantize_sym_int8(w1_f)
        wfc1_q, s_wfc1 = _quantize_sym_int8(wfc1_f)
        wfc2_q, s_wfc2 = _quantize_sym_int8(wfc2_f)
        s_acc1 = s_in * s_w1
        b1_q = _quantize_b_int24(b1_f, s_acc1)

        with torch.no_grad():
            xt = int8_to_float_tensor(x_val_i8).cpu()
            c1 = F.relu(F.conv2d(xt, torch.from_numpy(w1_f).float(), torch.from_numpy(b1_f).float(), padding=self.padding))
            if self.use_pool:
                c1 = F.max_pool2d(c1, 2)
            h1 = F.relu(F.linear(c1.flatten(1), torch.from_numpy(wfc1_f).float(), torch.from_numpy(bfc1_f).float()))
            s1_est = max(0, min(20, int(round(np.log2(max(float(np.quantile(c1.numpy(), 0.9995)) / 127.0 / max(s_acc1, 1e-12), 1e-12))))))
            s_a1_est = (2**s1_est) * s_acc1
            s2_est = max(0, min(20, int(round(np.log2(max(float(np.quantile(h1.numpy(), 0.9995)) / 127.0 / max(s_a1_est * s_wfc1, 1e-12), 1e-12))))))

        x_v = x_val_i8[:, np.newaxis, :, :]
        x_t = x_test_i8[:, np.newaxis, :, :]
        best_val = -1.0
        best_pair = (s1_est, s2_est)
        for s1 in range(max(0, s1_est - 2), s1_est + 3):
            a1 = _int_conv2d(x_v, w1_q, b1_q, self.padding, s1)
            if self.use_pool:
                a1 = _int_maxpool2d(a1, 2)
            s_a1 = (2**s1) * s_acc1
            s_acc2 = s_a1 * s_wfc1
            bfc1_q = _quantize_b_int24(bfc1_f, s_acc2)
            for s2 in range(max(0, s2_est - 2), s2_est + 3):
                h1_q = _int_linear(a1.reshape(len(a1), -1), wfc1_q, bfc1_q, relu_shift=s2)
                s_a2 = (2**s2) * s_acc2
                bfc2_q = _quantize_b_int24(bfc2_f, s_a2 * s_wfc2)
                logits = _int_linear(h1_q, wfc2_q, bfc2_q)
                acc = float(np.mean(logits.argmax(1) == y_val))
                if acc > best_val:
                    best_val = acc
                    best_pair = (s1, s2)

        s1, s2 = best_pair
        a1_t = _int_conv2d(x_t, w1_q, b1_q, self.padding, s1)
        if self.use_pool:
            a1_t = _int_maxpool2d(a1_t, 2)
        s_a1 = (2**s1) * s_acc1
        s_acc2 = s_a1 * s_wfc1
        bfc1_q = _quantize_b_int24(bfc1_f, s_acc2)
        h1_t = _int_linear(a1_t.reshape(len(a1_t), -1), wfc1_q, bfc1_q, relu_shift=s2)
        s_a2 = (2**s2) * s_acc2
        bfc2_q = _quantize_b_int24(bfc2_f, s_a2 * s_wfc2)
        logits_t = _int_linear(h1_t, wfc2_q, bfc2_q)
        return float(np.mean(logits_t.argmax(1) == y_test))


def count_deployed_params(model: nn.Module) -> int:
    total = 0
    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            total += m.weight.numel()
            if m.bias is not None:
                total += m.bias.numel()
            elif isinstance(m, nn.Conv2d):
                total += m.out_channels
    return total


def build_cnn_zoo() -> list[tuple[str, Any, int]]:
    """Return (name, constructor, approx_macs_per_image)."""
    return [
        ("A01_CNN_3x3p0_8ch (RTL)", lambda: SingleConvHeadCNN(8, 3, 0, False), 416),
        ("A02_CNN_3x3p0_16ch", lambda: SingleConvHeadCNN(16, 3, 0, False, 0.1), 832),
        ("A03_CNN_3x3p0_32ch", lambda: SingleConvHeadCNN(32, 3, 0, False, 0.15), 1664),
        ("A04_CNN_3x3p1_8ch_Pool2", lambda: SingleConvHeadCNN(8, 3, 1, True), 1280),
        ("A05_CNN_3x3p1_16ch_Pool2", lambda: SingleConvHeadCNN(16, 3, 1, True, 0.1), 2560),
        ("A06_CNN_3x3p1_8ch_NoPool", lambda: SingleConvHeadCNN(8, 3, 1, False, 0.1), 1664),
        ("A07_CNN_3x3p1_16ch_NoPool", lambda: SingleConvHeadCNN(16, 3, 1, False, 0.15), 3328),
        ("A08_CNN_2x2p0_8ch", lambda: SingleConvHeadCNN(8, 2, 0, False), 576),
        ("A09_CNN_2x2p0_16ch", lambda: SingleConvHeadCNN(16, 2, 0, False, 0.1), 1152),
        ("A10_CNN_2Layer_3x3p1_3x3p0", lambda: TwoLayerConvCNN(8, 3, 1, 16, 3, 0, 0.15), 5952),
        ("A11_CNN_2Layer_2x2p0_2x2p0", lambda: TwoLayerConvCNN(8, 2, 0, 16, 2, 0, 0.1), 2592),
        ("A12_CNN_MultiScale_3x3_2x2", lambda: MultiScale3x3And2x2CNN(8, 0.1), 1024),
        ("A13_CNN_2x2p0_16ch_HidFC", lambda: ConvHiddenFCCNN(16, 2, 0, 16, False, 0.15), 2944),
    ]


def load_curated_icon_bank() -> tuple[np.ndarray, list[np.ndarray], np.ndarray, list[str], dict[str, int]]:
    """Load Iconify + Emoji + PhyloPic clean 4-class dataset with designer-family group IDs."""
    paths: list[Path] = []
    labels: list[int] = []
    groups: list[str] = []
    counts = {c: 0 for c in CLASS_NAMES}

    sources = [
        ("iconify", DATASETS_DIR / "iconify_curated"),
        ("emoji", DATASETS_DIR / "emoji_icons"),
        ("phylopic", DATASETS_DIR / "phylopic_silhouettes"),
    ]
    for src_tag, root in sources:
        for cid, cname in enumerate(CLASS_NAMES):
            cdir = root / cname.lower()
            if not cdir.is_dir():
                continue
            for p in sorted(cdir.rglob("*")):
                if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
                    paths.append(p)
                    labels.append(cid)
                    counts[cname] += 1
                    # Group ID prevents variant-to-variant leakage (e.g. coolicons__cat-fill vs coolicons__cat-sharp)
                    if src_tag == "iconify":
                        prefix = p.stem.split("__")[0]
                        groups.append(f"iconify:{prefix}:{cname.lower()}")
                    elif src_tag == "emoji":
                        vendor = p.stem.split("_")[0]
                        groups.append(f"emoji:{vendor}:{cname.lower()}")
                    else:
                        groups.append(f"phylopic:{p.stem}")

    squares = []
    x_list = []
    for p in paths:
        fg = load_image_canonical(p)
        sq = tight_crop_square(fg, pad_frac=0.08, thresh=20)
        squares.append(sq)
        x_list.append(to_4x4_int8(sq))

    return np.stack(x_list, axis=0), squares, np.asarray(labels, dtype=np.int64), groups, counts


def eval_cnn_zoo(
    dataset_label: str,
    x_all: np.ndarray,
    y_all: np.ndarray,
    groups: list[str] | None = None,
    squares: list[np.ndarray] | None = None,
    aug_train_target: int = 0,
    n_splits: int = 4,
    epochs: int = 90,
) -> list[dict[str, Any]]:
    """Run K-fold CV across all 13 CNN architectures reporting FP32 + INT8 accuracy & gap."""
    device = get_device()
    rng = np.random.default_rng(SEED)
    if groups is not None:
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
        splits = list(splitter.split(x_all, y_all, groups))
    else:
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
        splits = list(splitter.split(x_all, y_all))

    results: list[dict[str, Any]] = []
    for arch_name, ctor, macs in build_cnn_zoo():
        tr_accs, va_accs, te_fp32_accs, te_int8_accs = [], [], [], []
        n_params = count_deployed_params(ctor())
        for fold, (trval_idx, te_idx) in enumerate(splits):
            # Carve out 15% val from trval cleanly
            sss_va = StratifiedShuffleSplit(n_splits=1, test_size=0.18, random_state=SEED + fold)
            tr_rel, va_rel = next(sss_va.split(x_all[trval_idx], y_all[trval_idx]))
            tr_idx = trval_idx[tr_rel]
            va_idx = trval_idx[va_rel]

            x_tr, y_tr = x_all[tr_idx], y_all[tr_idx]
            x_va, y_va = x_all[va_idx], y_all[va_idx]
            x_te, y_te = x_all[te_idx], y_all[te_idx]

            if aug_train_target > 0 and squares is not None:
                ax, ay = [x_tr], [y_tr]
                for cid in range(len(CLASS_NAMES)):
                    cls_tr = [int(i) for i in tr_idx if int(y_all[i]) == cid]
                    need = max(0, aug_train_target - len(cls_tr))
                    if need > 0 and cls_tr:
                        per_src = max(1, (need + len(cls_tr) - 1) // len(cls_tr))
                        gen = [to_4x4_int8(sa) for idx in cls_tr for sa in augment_square_u8(squares[idx], rng, per_src)][:need]
                        if gen:
                            ax.append(np.stack(gen, axis=0))
                            ay.append(np.full((len(gen),), cid, dtype=np.int64))
                x_tr = np.concatenate(ax, axis=0)
                y_tr = np.concatenate(ay, axis=0)

            set_seed(SEED + fold)
            model = ctor().to(device)
            bs = max(4, min(32, len(y_tr)))
            loader = DataLoader(ArrayInt8Dataset(x_tr, y_tr), batch_size=bs, shuffle=True)
            opt = torch.optim.AdamW(model.parameters(), lr=5e-3, weight_decay=2e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
            crit = nn.CrossEntropyLoss()

            xt = int8_to_float_tensor(x_tr).to(device)
            yt = torch.from_numpy(y_tr).to(device)
            xv = int8_to_float_tensor(x_va).to(device)
            yv = torch.from_numpy(y_va).to(device)
            xe = int8_to_float_tensor(x_te).to(device)
            ye = torch.from_numpy(y_te).to(device)

            best_va = -1.0
            best_tr = 0.0
            best_state = copy.deepcopy(model.state_dict())
            for _ in range(epochs):
                model.train()
                for xb, yb in loader:
                    xb, yb = xb.to(device), yb.to(device)
                    opt.zero_grad(set_to_none=True)
                    loss = crit(model(xb), yb)
                    loss.backward()
                    opt.step()
                sched.step()
                model.eval()
                with torch.no_grad():
                    va_acc = float((model(xv).argmax(1) == yv).float().mean().item())
                    tr_acc = float((model(xt).argmax(1) == yt).float().mean().item())
                if va_acc >= best_va:
                    best_va = va_acc
                    best_tr = tr_acc
                    best_state = copy.deepcopy(model.state_dict())

            model.load_state_dict(best_state)
            model.eval()
            with torch.no_grad():
                te_fp32 = float((model(xe).argmax(1) == ye).float().mean().item())
            te_int8 = model.evaluate_int8_dataset(x_va, y_va, x_te, y_te)

            tr_accs.append(best_tr)
            va_accs.append(best_va)
            te_fp32_accs.append(te_fp32)
            te_int8_accs.append(te_int8)

        results.append({
            "dataset": dataset_label,
            "arch": arch_name,
            "params": n_params,
            "macs": macs,
            "train_acc": round(float(np.mean(tr_accs)) * 100, 2),
            "val_acc": round(float(np.mean(va_accs)) * 100, 2),
            "test_fp32": round(float(np.mean(te_fp32_accs)) * 100, 2),
            "test_int8": round(float(np.mean(te_int8_accs)) * 100, 2),
            "overfit_gap": round(float(np.mean(tr_accs) - np.mean(va_accs)) * 100, 2),
        })
        print(f"[{dataset_label}] {arch_name:28s} | Params={n_params:>4} MACs={macs:>4} | Test_FP32={results[-1]['test_fp32']:5.2f}% Test_INT8={results[-1]['test_int8']:5.2f}% Gap={results[-1]['overfit_gap']:5.2f}%")
    return results


def load_pixel_art_4class(max_per_class: int = 800) -> tuple[np.ndarray, np.ndarray]:
    import cv2
    kpa = Path(r"C:\Users\Lenovo\.cache\kagglehub\datasets\ebrahimelgazar\pixel-art\versions\1")
    x_raw = np.load(kpa / "sprites.npy")
    y_oh = np.load(kpa / "sprites_labels.npy").argmax(axis=1)
    sx, sy = [], []
    for cid in range(4):
        idx = np.where(y_oh == cid)[0][:max_per_class]
        for i in idx:
            g16 = cv2.cvtColor(x_raw[i], cv2.COLOR_RGB2GRAY)
            border = np.concatenate([g16[0, :], g16[-1, :], g16[:, 0], g16[:, -1]])
            if float(np.median(border)) > 200:
                g16 = 255 - g16
            g4 = cv2.resize(g16, (4, 4), interpolation=cv2.INTER_AREA)
            sx.append((g4.astype(np.int32) - 128).astype(np.int8))
            sy.append(cid)
    return np.stack(sx, axis=0), np.asarray(sy, dtype=np.int64)


def main() -> None:
    x_icon, sq_icon, y_icon, g_icon, counts = load_curated_icon_bank()
    print(f"[Icon+Silhouette Bank] Total={len(y_icon)}, counts={counts}, unique_groups={len(set(g_icon))}")

    # 1. Group-Aware CV (Zero designer-family leakage) with Train-Only Aug
    res_group_aug = eval_cnn_zoo(
        "Icon+Silhouette Bank (GroupSplit, TrainAug 250/cls)",
        x_icon, y_icon, groups=g_icon, squares=sq_icon, aug_train_target=250, n_splits=4, epochs=90
    )

    # 2. Stratified K-Fold CV (Raw without aug) on Icon+Silhouette Bank
    res_raw = eval_cnn_zoo(
        "Icon+Silhouette Bank (Raw, Stratified 4-Fold)",
        x_icon, y_icon, groups=None, squares=None, aug_train_target=0, n_splits=4, epochs=90
    )

    # 3. Kaggle Pixel-Art (16x16->4x4, 3,200 sprites) across all 13 CNNs
    x_pa, y_pa = load_pixel_art_4class(max_per_class=800)
    res_pa = eval_cnn_zoo(
        "Kaggle Pixel-Art (4x4, 3200 sprites, 3-Fold)",
        x_pa, y_pa, groups=None, squares=None, aug_train_target=0, n_splits=3, epochs=75
    )

    out_path = RESULTS_DIR / "cnn_arch_search.json"
    out_path.write_text(
        json.dumps(
            {
                "icon_bank_counts": counts,
                "group_split_aug": res_group_aug,
                "raw_stratified": res_raw,
                "kaggle_pixel_art": res_pa,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved CNN architecture search report -> {out_path}")


if __name__ == "__main__":
    main()
