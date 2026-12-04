"""Hardware-constrained 4x4 TinyCNN model and BatchNorm folding utilities."""

from __future__ import annotations

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import CONV_PADDING, GAP_SHIFT, NUM_CLASSES


class TinyCNN(nn.Module):
    """Hardware-constrained 4-class CNN for 4x4 grayscale images (1,316 inference params).

    Topology:
        Input  : 4x4x1
        Conv1  : 3x3 pad=1 (1 -> 8)  -> 4x4x8 + optional BN + ReLU
        Pool1  : 2x2 max stride 2    -> 2x2x8
        Conv2  : 3x3 pad=1 (8 -> 16) -> 2x2x16 + optional BN + ReLU
        Pool2  : 2x2 sum / 4         -> 16 (matches hardware sum >> 2)
        FC1    : Linear(16 -> 4)     -> 4 logits
    """

    def __init__(self, use_bn: bool = True, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()
        self.use_bn = use_bn
        self.gap_divisor = float(1 << GAP_SHIFT)  # 4.0 for >> 2

        self.conv1 = nn.Conv2d(
            1, 8, kernel_size=3, stride=1, padding=CONV_PADDING, bias=True
        )
        self.bn1 = nn.BatchNorm2d(8) if use_bn else nn.Identity()
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.conv2 = nn.Conv2d(
            8, 16, kernel_size=3, stride=1, padding=CONV_PADDING, bias=True
        )
        self.bn2 = nn.BatchNorm2d(16) if use_bn else nn.Identity()

        self.fc1 = nn.Linear(16, num_classes, bias=True)

    def forward_with_intermediates(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Run forward pass and return logits along with intermediate layer activations."""
        c1 = F.relu(self.bn1(self.conv1(x)))
        p1 = self.pool1(c1)
        c2 = F.relu(self.bn2(self.conv2(p1)))
        # Match hardware GlobalAvgPool: sum of 4 (2x2) pixels >> 2 (divide by 4)
        p2 = c2.sum(dim=(2, 3)) / self.gap_divisor
        logits = self.fc1(p2)

        intermediates = {
            "conv1": c1,
            "pool1": p1,
            "conv2": c2,
            "pool2": p2,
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
    """Return an inference-only TinyCNN(use_bn=False) with BatchNorm folded into Conv layers."""
    model_eval = copy.deepcopy(model).eval()
    device = next(model_eval.parameters()).device

    folded = TinyCNN(use_bn=False, num_classes=model_eval.fc1.out_features).to(device)
    folded.eval()

    if model_eval.use_bn:
        w1, b1 = _fold_conv_and_bn(model_eval.conv1, model_eval.bn1)  # type: ignore[arg-type]
        w2, b2 = _fold_conv_and_bn(model_eval.conv2, model_eval.bn2)  # type: ignore[arg-type]
    else:
        w1 = model_eval.conv1.weight.detach().clone()
        b1 = model_eval.conv1.bias.detach().clone()
        w2 = model_eval.conv2.weight.detach().clone()
        b2 = model_eval.conv2.bias.detach().clone()

    folded.conv1.weight.copy_(w1)
    folded.conv1.bias.copy_(b1)
    folded.conv2.weight.copy_(w2)
    folded.conv2.bias.copy_(b2)
    folded.fc1.weight.copy_(model_eval.fc1.weight.detach().clone())
    folded.fc1.bias.copy_(model_eval.fc1.bias.detach().clone())

    return folded


def count_parameters(model: nn.Module) -> int:
    """Count total trainable/stored scalar parameters in a model."""
    return sum(int(p.numel()) for p in model.parameters())
