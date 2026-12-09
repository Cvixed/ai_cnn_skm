"""Hardware-constrained 4x4 Grayscale TinyCNN (Conv1 3x3 pad=0 -> Flatten -> FC1) & BN folding."""

from __future__ import annotations

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import (
    CONV1_KERNEL,
    CONV1_OUT_CH,
    CONV_PADDING,
    FC1_IN_FEATURES,
    IN_CHANNELS,
    NUM_CLASSES,
)


class TinyCNN(nn.Module):
    """Hardware-constrained 4-class CNN for 4x4 grayscale images with 0 padding (212 params).

    Topology:
        Input   : 4x4x1
        Conv1   : 3x3 valid (pad=0, 1 -> 8) -> 2x2x8 + optional BN + ReLU
        Flatten : CHW order                  -> 32
        FC1     : Linear(32 -> 4)            -> 4 logits
    """

    def __init__(self, use_bn: bool = True, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()
        self.use_bn = use_bn

        self.conv1 = nn.Conv2d(
            IN_CHANNELS,
            CONV1_OUT_CH,
            kernel_size=CONV1_KERNEL,
            stride=1,
            padding=CONV_PADDING,
            bias=True,
        )
        self.bn1 = nn.BatchNorm2d(CONV1_OUT_CH) if use_bn else nn.Identity()
        self.fc1 = nn.Linear(FC1_IN_FEATURES, num_classes, bias=True)

    def forward_with_intermediates(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Run forward pass and return logits along with intermediate layer activations."""
        c1 = F.relu(self.bn1(self.conv1(x)))
        flat = c1.flatten(start_dim=1)
        logits = self.fc1(flat)

        intermediates = {
            "conv1": c1,
            "flatten": flat,
            "logits": logits,
        }
        return logits, intermediates

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Standard forward pass returning raw class logits."""
        logits, _ = self.forward_with_intermediates(x)
        return logits


def _fold_conv_and_bn(
    conv: nn.Conv2d, bn: nn.BatchNorm2d
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fold BatchNorm2d parameters algebraically into preceding Conv2d weights and bias."""
    if conv.bias is None:
        bias = torch.zeros(conv.out_channels, device=conv.weight.device, dtype=conv.weight.dtype)
    else:
        bias = conv.bias

    inv_std = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    w_folded = conv.weight * inv_std.view(-1, 1, 1, 1)
    b_folded = bn.bias + (bias - bn.running_mean) * inv_std
    return w_folded.detach().clone(), b_folded.detach().clone()


@torch.no_grad()
def fold_batchnorm(model: TinyCNN) -> TinyCNN:
    """Return an inference-only TinyCNN(use_bn=False) with BatchNorm folded into Conv1."""
    model_eval = copy.deepcopy(model).eval()
    device = next(model_eval.parameters()).device

    folded = TinyCNN(use_bn=False, num_classes=model_eval.fc1.out_features).to(device)
    folded.eval()

    if model_eval.use_bn:
        w1, b1 = _fold_conv_and_bn(model_eval.conv1, model_eval.bn1)  # type: ignore[arg-type]
    else:
        w1 = model_eval.conv1.weight.detach().clone()
        b1 = model_eval.conv1.bias.detach().clone()

    folded.conv1.weight.copy_(w1)
    folded.conv1.bias.copy_(b1)
    folded.fc1.weight.copy_(model_eval.fc1.weight.detach().clone())
    folded.fc1.bias.copy_(model_eval.fc1.bias.detach().clone())

    return folded


def count_parameters(model: nn.Module) -> int:
    """Count total trainable/stored scalar parameters in a model."""
    return sum(int(p.numel()) for p in model.parameters())
