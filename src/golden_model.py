"""Pure-integer NumPy bit-accurate reference emulator (Golden Model) matching Verilog RTL."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from src.config import (
    CONV_PADDING,
    GAP_SHIFT,
    IMG_SIZE,
    INT8_MAX,
    INT8_MIN,
    INT24_MAX,
    INT24_MIN,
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
    """Pure-integer NumPy emulator performing exact INT24 MACs, bit-shifts, and INT8 clamping."""

    conv1_w: np.ndarray  # (8, 1, 3, 3) int8
    conv1_b: np.ndarray  # (8,) int32 (INT24 range)
    shift_conv1: int
    conv2_w: np.ndarray  # (16, 8, 3, 3) int8
    conv2_b: np.ndarray  # (16,) int32 (INT24 range)
    shift_conv2: int
    fc1_w: np.ndarray  # (4, 16) int8
    fc1_b: np.ndarray  # (4,) int32 (INT24 range)
    gap_shift: int = GAP_SHIFT
    padding: int = CONV_PADDING

    def __post_init__(self) -> None:
        self.conv1_w = np.ascontiguousarray(self.conv1_w, dtype=np.int8)
        self.conv1_b = np.ascontiguousarray(self.conv1_b, dtype=np.int32)
        self.conv2_w = np.ascontiguousarray(self.conv2_w, dtype=np.int8)
        self.conv2_b = np.ascontiguousarray(self.conv2_b, dtype=np.int32)
        self.fc1_w = np.ascontiguousarray(self.fc1_w, dtype=np.int8)
        self.fc1_b = np.ascontiguousarray(self.fc1_b, dtype=np.int32)
        self.shift_conv1 = int(self.shift_conv1)
        self.shift_conv2 = int(self.shift_conv2)
        self.gap_shift = int(self.gap_shift)

        if self.conv1_w.shape != (8, 1, 3, 3):
            raise ValueError(f"conv1_w shape mismatch: {self.conv1_w.shape}")
        if self.conv2_w.shape != (16, 8, 3, 3):
            raise ValueError(f"conv2_w shape mismatch: {self.conv2_w.shape}")
        if self.fc1_w.shape != (4, 16):
            raise ValueError(f"fc1_w shape mismatch: {self.fc1_w.shape}")

    @staticmethod
    def _conv2d_single_int(
        x_int8: np.ndarray,
        w_int8: np.ndarray,
        b_int32: np.ndarray,
        shift: int,
        padding: int = CONV_PADDING,
    ) -> tuple[np.ndarray, int]:
        """Single-image 3x3 Conv2D with zero-padding, INT24 MAC, ReLU, >>> shift, and INT8 clamp."""
        c_in, _, _ = x_int8.shape
        c_out, w_cin, kh, kw = w_int8.shape
        if c_in != w_cin or kh != 3 or kw != 3:
            raise ValueError("Invalid Conv2D kernel/channel dimensions")

        if padding > 0:
            x_padded = np.pad(
                x_int8,
                ((0, 0), (padding, padding), (padding, padding)),
                mode="constant",
                constant_values=0,
            )
        else:
            x_padded = x_int8

        _, h_pad, w_pad = x_padded.shape
        h_out = h_pad - 2
        w_out = w_pad - 2
        out = np.zeros((c_out, h_out, w_out), dtype=np.int8)
        max_abs_acc = 0

        x_i64 = x_padded.astype(np.int64)
        w_i64 = w_int8.astype(np.int64)
        b_i64 = b_int32.astype(np.int64)

        for oc in range(c_out):
            bias_val = int(b_i64[oc])
            for r in range(h_out):
                for c in range(w_out):
                    acc = bias_val
                    for ic in range(c_in):
                        for kr in range(3):
                            for kc in range(3):
                                acc += int(x_i64[ic, r + kr, c + kc]) * int(
                                    w_i64[oc, ic, kr, kc]
                                )
                    abs_acc = abs(acc)
                    if abs_acc > max_abs_acc:
                        max_abs_acc = abs_acc
                    # Saturate to INT24 before ReLU & arithmetic right shift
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
    def _maxpool2x2_single_int(x_int8: np.ndarray) -> np.ndarray:
        """Single-image 2x2 stride-2 MaxPool2D on INT8 feature map."""
        c, h, w = x_int8.shape
        h_out = h // 2
        w_out = w // 2
        out = np.zeros((c, h_out, w_out), dtype=np.int8)
        for ch in range(c):
            for r in range(h_out):
                for col in range(w_out):
                    m = x_int8[ch, 2 * r : 2 * r + 2, 2 * col : 2 * col + 2].max()
                    out[ch, r, col] = m
        return out

    @staticmethod
    def _gap_single_int(x_int8: np.ndarray, gap_shift: int) -> np.ndarray:
        """Global average pool: sum of 2x2 pixels >> gap_shift, clamped to INT8 [-128, 127]."""
        c, _, _ = x_int8.shape
        out = np.zeros((c,), dtype=np.int8)
        for ch in range(c):
            s = int(np.sum(x_int8[ch].astype(np.int32)))
            shifted = s >> gap_shift
            if shifted > INT8_MAX:
                shifted = INT8_MAX
            elif shifted < INT8_MIN:
                shifted = INT8_MIN
            out[ch] = np.int8(shifted)
        return out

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

        c1, max_c1 = self._conv2d_single_int(
            arr, self.conv1_w, self.conv1_b, self.shift_conv1, padding=self.padding
        )
        p1 = self._maxpool2x2_single_int(c1)
        c2, max_c2 = self._conv2d_single_int(
            p1, self.conv2_w, self.conv2_b, self.shift_conv2, padding=self.padding
        )
        p2 = self._gap_single_int(c2, self.gap_shift)
        logits, max_fc1 = self._fc_single_int(p2, self.fc1_w, self.fc1_b)
        pred = int(np.argmax(logits))

        result: dict[str, Any] = {
            "pred": pred,
            "logits": logits,
            "max_abs_acc": {
                "conv1": max_c1,
                "conv2": max_c2,
                "fc1": max_fc1,
            },
        }
        if return_intermediates:
            result["intermediates"] = {
                "input": arr,
                "conv1": c1,
                "pool1": p1,
                "conv2": c2,
                "pool2": p2,
            }
        return result

    @staticmethod
    def _conv2d_batch_int(
        x_int8: np.ndarray,
        w_int8: np.ndarray,
        b_int32: np.ndarray,
        shift: int,
        padding: int = CONV_PADDING,
    ) -> tuple[np.ndarray, int]:
        """Vectorized pure-integer Conv2D matching _conv2d_single_int bit-for-bit."""
        # x_int8: (N, C_in, H, W)
        if padding > 0:
            x_padded = np.pad(
                x_int8,
                ((0, 0), (0, 0), (padding, padding), (padding, padding)),
                mode="constant",
                constant_values=0,
            )
        else:
            x_padded = x_int8
        patches = sliding_window_view(x_padded, window_shape=(3, 3), axis=(2, 3))
        # patches: (N, C_in, H_out, W_out, 3, 3) -> int64 MAC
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
        """Vectorized pure-integer batch inference on (N, 4, 4) INT8 images."""
        arr = np.asarray(imgs_int8, dtype=np.int8)
        if arr.ndim == 3:
            arr = arr[:, np.newaxis, :, :]
        elif arr.ndim != 4 or arr.shape[1:] != (1, IMG_SIZE, IMG_SIZE):
            raise ValueError(
                f"Expected (N, {IMG_SIZE}, {IMG_SIZE}) or (N, 1, {IMG_SIZE}, {IMG_SIZE}), got {arr.shape}"
            )

        c1, max_c1 = self._conv2d_batch_int(
            arr, self.conv1_w, self.conv1_b, self.shift_conv1, padding=self.padding
        )
        # MaxPool 2x2 stride 2: (N, 8, 4, 4) -> (N, 8, 2, 2)
        n, c, h, w = c1.shape
        p1 = c1.reshape(n, c, h // 2, 2, w // 2, 2).max(axis=(3, 5))

        c2, max_c2 = self._conv2d_batch_int(
            p1, self.conv2_w, self.conv2_b, self.shift_conv2, padding=self.padding
        )
        # GlobalAvgPool 2x2: sum >> gap_shift, clamped to INT8
        sum_p2 = c2.astype(np.int32).sum(axis=(2, 3))
        p2 = clip_int8(sum_p2 >> self.gap_shift)

        # FC1: (N, 16) @ (16, 4) + b -> INT24
        acc_fc = p2.astype(np.int64) @ self.fc1_w.astype(np.int64).T + self.fc1_b.astype(np.int64)
        max_fc1 = int(np.max(np.abs(acc_fc))) if acc_fc.size > 0 else 0
        logits = clip_int24(acc_fc)
        preds = np.argmax(logits, axis=1).astype(np.int64)

        return {
            "preds": preds,
            "logits": logits,
            "max_abs_acc": {
                "conv1": max_c1,
                "conv2": max_c2,
                "fc1": max_fc1,
            },
        }
