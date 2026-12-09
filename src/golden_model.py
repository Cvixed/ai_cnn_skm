"""Pure-integer NumPy bit-accurate Golden Model for 4x4 Grayscale CNN (pad=0)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from src.config import (
    CONV1_KERNEL,
    CONV1_OUT_CH,
    FC1_IN_FEATURES,
    IMG_SIZE,
    IN_CHANNELS,
    INT8_MAX,
    INT8_MIN,
    INT24_MAX,
    INT24_MIN,
    NUM_CLASSES,
)


def clip_int24(x: np.ndarray) -> np.ndarray:
    """Saturate integer array to signed 24-bit range [-8388608, 8388607]."""
    return np.clip(x, INT24_MIN, INT24_MAX).astype(np.int32)


def clip_int8(x: np.ndarray) -> np.ndarray:
    """Saturate integer array to signed 8-bit range [-128, 127]."""
    return np.clip(x, INT8_MIN, INT8_MAX).astype(np.int8)


def clip_relu_int8(x: np.ndarray) -> np.ndarray:
    """Apply ReLU and saturate to signed INT8 non-negative range [0, 127]."""
    return np.clip(x, 0, INT8_MAX).astype(np.int8)


@dataclass
class GoldenCNN:
    """Pure-integer NumPy emulator for Conv1 (3x3 pad=0) -> Flatten(32) -> FC1 (32->4)."""

    conv1_w: np.ndarray  # (8, 1, 3, 3) int8
    conv1_b: np.ndarray  # (8,) int32 (INT24 range)
    shift_conv1: int
    fc1_w: np.ndarray    # (4, 32) int8
    fc1_b: np.ndarray    # (4,) int32 (INT24 range)

    def __post_init__(self) -> None:
        self.conv1_w = np.ascontiguousarray(self.conv1_w, dtype=np.int8)
        self.conv1_b = np.ascontiguousarray(self.conv1_b, dtype=np.int32)
        self.fc1_w = np.ascontiguousarray(self.fc1_w, dtype=np.int8)
        self.fc1_b = np.ascontiguousarray(self.fc1_b, dtype=np.int32)
        self.shift_conv1 = int(self.shift_conv1)

        if self.conv1_w.shape != (CONV1_OUT_CH, IN_CHANNELS, CONV1_KERNEL, CONV1_KERNEL):
            raise ValueError(f"conv1_w shape mismatch: {self.conv1_w.shape}")
        if self.conv1_b.shape != (CONV1_OUT_CH,):
            raise ValueError(f"conv1_b shape mismatch: {self.conv1_b.shape}")
        if self.fc1_w.shape != (NUM_CLASSES, FC1_IN_FEATURES):
            raise ValueError(f"fc1_w shape mismatch: {self.fc1_w.shape}")
        if self.fc1_b.shape != (NUM_CLASSES,):
            raise ValueError(f"fc1_b shape mismatch: {self.fc1_b.shape}")

    @staticmethod
    def _conv2d_single_int(
        x_int8: np.ndarray,
        w_int8: np.ndarray,
        b_int32: np.ndarray,
        shift: int,
    ) -> tuple[np.ndarray, int]:
        """Single-image valid 3x3 Conv2D with INT24 MAC, ReLU, >>> shift, and INT8 clamp."""
        c_in, h_in, w_in = x_int8.shape
        c_out, w_cin, kh, kw = w_int8.shape
        if c_in != w_cin or kh != CONV1_KERNEL or kw != CONV1_KERNEL:
            raise ValueError("Invalid Conv2D kernel/channel dimensions")

        h_out = h_in - kh + 1
        w_out = w_in - kw + 1
        out = np.zeros((c_out, h_out, w_out), dtype=np.int8)
        max_abs_acc = 0

        x_i64 = x_int8.astype(np.int64)
        w_i64 = w_int8.astype(np.int64)
        b_i64 = b_int32.astype(np.int64)

        for oc in range(c_out):
            bias_val = int(b_i64[oc])
            for r in range(h_out):
                for c in range(w_out):
                    acc = bias_val
                    for ic in range(c_in):
                        for kr in range(kh):
                            for kc in range(kw):
                                acc += int(x_i64[ic, r + kr, c + kc]) * int(
                                    w_i64[oc, ic, kr, kc]
                                )
                    abs_acc = abs(acc)
                    if abs_acc > max_abs_acc:
                        max_abs_acc = abs_acc
                    if acc > INT24_MAX:
                        acc = INT24_MAX
                    elif acc < INT24_MIN:
                        acc = INT24_MIN
                    if acc <= 0:
                        q_val = 0
                    else:
                        shifted = acc >> shift
                        q_val = INT8_MAX if shifted > INT8_MAX else shifted
                    out[oc, r, c] = np.int8(q_val)
        return out, max_abs_acc

    @staticmethod
    def _fc_single_int(
        x_int8: np.ndarray, w_int8: np.ndarray, b_int32: np.ndarray
    ) -> tuple[np.ndarray, int]:
        """Single-image FC layer returning signed INT24 logits and max abs accumulator."""
        c_out, c_in = w_int8.shape
        logits = np.zeros((c_out,), dtype=np.int32)
        max_abs_acc = 0

        x_i64 = x_int8.astype(np.int64)
        w_i64 = w_int8.astype(np.int64)
        b_i64 = b_int32.astype(np.int64)

        for oc in range(c_out):
            acc = int(b_i64[oc])
            for ic in range(c_in):
                acc += int(x_i64[ic]) * int(w_i64[oc, ic])
            abs_acc = abs(acc)
            if abs_acc > max_abs_acc:
                max_abs_acc = abs_acc
            if acc > INT24_MAX:
                acc = INT24_MAX
            elif acc < INT24_MIN:
                acc = INT24_MIN
            logits[oc] = np.int32(acc)
        return logits, max_abs_acc

    def forward_single(
        self, img_int8: np.ndarray, return_intermediates: bool = False
    ) -> dict[str, Any]:
        """Run bit-exact integer inference on a single (4, 4) or (1, 4, 4) INT8 image."""
        arr = np.asarray(img_int8, dtype=np.int8)
        if arr.shape == (IMG_SIZE, IMG_SIZE):
            arr = arr[np.newaxis, :, :]
        elif arr.shape != (1, IMG_SIZE, IMG_SIZE):
            raise ValueError(
                f"Expected ({IMG_SIZE}, {IMG_SIZE}) or (1, {IMG_SIZE}, {IMG_SIZE}) INT8 image, got {arr.shape}"
            )

        c1, max_c1 = self._conv2d_single_int(arr, self.conv1_w, self.conv1_b, self.shift_conv1)
        flat = np.ascontiguousarray(c1).reshape(-1)
        logits, max_fc1 = self._fc_single_int(flat, self.fc1_w, self.fc1_b)
        pred = int(np.argmax(logits))

        result: dict[str, Any] = {
            "pred": pred,
            "logits": logits,
            "max_abs_acc": {
                "conv1": max_c1,
                "fc1": max_fc1,
            },
        }
        if return_intermediates:
            result["intermediates"] = {
                "input": arr,
                "conv1": c1,
                "flatten": flat,
            }
        return result

    @staticmethod
    def _conv2d_batch_int(
        x_int8: np.ndarray,
        w_int8: np.ndarray,
        b_int32: np.ndarray,
        shift: int,
    ) -> tuple[np.ndarray, int]:
        """Vectorized pure-integer valid 3x3 Conv2D matching _conv2d_single_int bit-for-bit."""
        patches = sliding_window_view(x_int8, window_shape=(CONV1_KERNEL, CONV1_KERNEL), axis=(2, 3))
        acc = np.einsum(
            "nihwkl,oikl->nohw",
            patches.astype(np.int64),
            w_int8.astype(np.int64),
            optimize=True,
        )
        acc = acc + b_int32.astype(np.int64)[None, :, None, None]
        max_abs_acc = int(np.max(np.abs(acc))) if acc.size > 0 else 0

        acc = np.clip(acc, INT24_MIN, INT24_MAX)
        acc = np.maximum(acc, 0)
        acc = acc >> shift
        out = np.clip(acc, 0, INT8_MAX).astype(np.int8)
        return out, max_abs_acc

    def forward_batch(self, imgs_int8: np.ndarray) -> dict[str, Any]:
        """Vectorized pure-integer batch inference on (N, 4, 4) or (N, 1, 4, 4) INT8 images."""
        arr = np.asarray(imgs_int8, dtype=np.int8)
        if arr.ndim == 3:
            if arr.shape[1:] != (IMG_SIZE, IMG_SIZE):
                raise ValueError(f"Expected (N, {IMG_SIZE}, {IMG_SIZE}), got {arr.shape}")
            arr = arr[:, np.newaxis, :, :]
        elif arr.ndim != 4 or arr.shape[1:] != (1, IMG_SIZE, IMG_SIZE):
            raise ValueError(
                f"Expected (N, {IMG_SIZE}, {IMG_SIZE}) or (N, 1, {IMG_SIZE}, {IMG_SIZE}), got {arr.shape}"
            )

        c1, max_c1 = self._conv2d_batch_int(arr, self.conv1_w, self.conv1_b, self.shift_conv1)
        flat = np.ascontiguousarray(c1).reshape(c1.shape[0], -1)

        acc_fc = (
            flat.astype(np.int64) @ self.fc1_w.astype(np.int64).T
            + self.fc1_b.astype(np.int64)
        )
        max_fc1 = int(np.max(np.abs(acc_fc))) if acc_fc.size > 0 else 0
        logits = clip_int24(acc_fc)
        preds = np.argmax(logits, axis=1).astype(np.int64)

        return {
            "preds": preds,
            "logits": logits,
            "max_abs_acc": {
                "conv1": max_c1,
                "fc1": max_fc1,
            },
        }
