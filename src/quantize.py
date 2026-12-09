"""Symmetric per-layer INT8 quantization with power-of-two shift optimization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from src.config import (
    INT24_MAX,
    INT24_MIN,
    WEIGHT_INT8_MAX,
    WEIGHT_INT8_MIN,
)
from src.dataset import int8_to_float_tensor
from src.golden_model import GoldenCNN
from src.model import TinyCNN, fold_batchnorm


@dataclass
class QuantizedModelData:
    """Container holding quantized integer weights/biases, scales, shifts, and calibration stats."""

    golden: GoldenCNN
    scales: dict[str, float]
    shifts: dict[str, int]
    calibration_val_acc_fp32: float
    calibration_val_acc_int8: float
    calibration_max_abs_acc: dict[str, int]

    def to_summary_dict(self) -> dict[str, Any]:
        """Serialize scalar scales, shifts, and calibration info to JSON-safe dict."""
        return {
            "scales": {k: float(v) for k, v in self.scales.items()},
            "shifts": {k: int(v) for k, v in self.shifts.items()},
            "calibration_val_acc_fp32": float(self.calibration_val_acc_fp32),
            "calibration_val_acc_int8": float(self.calibration_val_acc_int8),
            "calibration_max_abs_acc": {
                k: int(v) for k, v in self.calibration_max_abs_acc.items()
            },
        }


def _quantize_symmetric_int8(tensor: torch.Tensor) -> tuple[np.ndarray, float]:
    """Quantize a weight tensor symmetrically into [-127, 127] INT8."""
    arr = tensor.detach().cpu().numpy().astype(np.float64)
    max_abs = float(np.max(np.abs(arr)))
    scale = (max_abs / float(WEIGHT_INT8_MAX)) if max_abs > 1e-12 else 1.0
    q = np.rint(arr / scale)
    q = np.clip(q, WEIGHT_INT8_MIN, WEIGHT_INT8_MAX).astype(np.int8)
    return q, scale


def _quantize_bias_int24(bias: torch.Tensor, acc_scale: float) -> np.ndarray:
    """Quantize float bias to signed INT24 using accumulator scale."""
    arr = bias.detach().cpu().numpy().astype(np.float64)
    q = np.rint(arr / acc_scale)
    q = np.clip(q, INT24_MIN, INT24_MAX).astype(np.int32)
    return q


def _estimate_shift(target_act_scale: float, acc_scale: float) -> int:
    """Estimate power-of-two shift such that 2^shift * acc_scale ~= target_act_scale."""
    ratio = max(target_act_scale / max(acc_scale, 1e-12), 1e-12)
    shift = int(round(np.log2(ratio)))
    return max(0, min(shift, 20))


@torch.no_grad()
def quantize_and_calibrate(
    model: TinyCNN,
    x_val_int8: np.ndarray,
    y_val: np.ndarray,
    shift_search_radius: int = 3,
) -> QuantizedModelData:
    """Fold BN, quantize Layer1+FC1 symmetrically to INT8, and optimize Layer1 bit-shift."""
    folded = fold_batchnorm(model).cpu().eval()

    # Input scale: float = int8 / 128.0 -> S_in = 2^-7
    s_in = 1.0 / 128.0

    w1_int8, s_w1 = _quantize_symmetric_int8(folded.l1.weight)  # type: ignore[arg-type]
    w_fc_int8, s_w_fc = _quantize_symmetric_int8(folded.fc1.weight)

    s_acc1 = s_in * s_w1
    b1_int24 = _quantize_bias_int24(folded.l1.bias, s_acc1)  # type: ignore[arg-type]

    x_val_tensor = int8_to_float_tensor(x_val_int8)
    logits_fp32, inter = folded.forward_with_intermediates(x_val_tensor)
    fp32_preds = logits_fp32.argmax(dim=1).numpy()
    fp32_val_acc = float(np.mean(fp32_preds == y_val))

    l1_max = float(np.quantile(inter["l1"].numpy(), 0.9995))
    s_a1_est = max(l1_max / 127.0, 1e-6)
    shift1_est = _estimate_shift(s_a1_est, s_acc1)

    best_acc = -1.0
    best_data: tuple[GoldenCNN, dict[str, float], dict[str, int], dict[str, int]] | None = None

    s1_candidates = range(
        max(0, shift1_est - shift_search_radius), shift1_est + shift_search_radius + 1
    )
    for s1 in s1_candidates:
        s_a1 = float(2**s1) * s_acc1
        s_acc_fc = s_a1 * s_w_fc
        b_fc_int24 = _quantize_bias_int24(folded.fc1.bias, s_acc_fc)

        candidate_golden = GoldenCNN(
            l1_w=w1_int8,
            l1_b=b1_int24,
            shift_l1=s1,
            fc1_w=w_fc_int8,
            fc1_b=b_fc_int24,
            arch=folded.arch,
        )

        res = candidate_golden.forward_batch(x_val_int8)
        max_accs = res["max_abs_acc"]
        if any(v > INT24_MAX for v in max_accs.values()):
            continue

        acc = float(np.mean(res["preds"] == y_val))
        tie_score = -abs(s1 - shift1_est) * 1e-6
        if acc + tie_score > best_acc:
            best_acc = acc + tie_score
            scales = {
                "input": s_in,
                "l1_weight": s_w1,
                "l1_acc": s_acc1,
                "l1_act": s_a1,
                "fc1_weight": s_w_fc,
                "fc1_acc": s_acc_fc,
            }
            shifts = {"l1": int(s1)}
            best_data = (candidate_golden, scales, shifts, max_accs)

    if best_data is None:
        raise RuntimeError("No valid INT24-safe shift combination found during calibration.")

    golden_model, scales, shifts, max_accs = best_data
    exact_val_acc = float(np.mean(golden_model.forward_batch(x_val_int8)["preds"] == y_val))

    return QuantizedModelData(
        golden=golden_model,
        scales=scales,
        shifts=shifts,
        calibration_val_acc_fp32=fp32_val_acc,
        calibration_val_acc_int8=exact_val_acc,
        calibration_max_abs_acc=max_accs,
    )
