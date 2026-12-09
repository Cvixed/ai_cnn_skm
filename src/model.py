"""4 hardware-constrained 4x4 Grayscale (0-padding) model architectures and BN folding."""

from __future__ import annotations

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import DEFAULT_ARCH, IMG_SIZE, IN_CHANNELS, NUM_CLASSES, get_arch_spec


class TinyCNN(nn.Module):
    """Unified 4-class model supporting 4 hardware-friendly 4x4 Grayscale architectures.

    Architectures (all 4x4x1 input, 0 padding, INT8-quantizable):
        - cnn_pad0  : Conv2d(1->8, 3x3, pad=0) -> 2x2x8 (32)   -> Linear(32->4)   [212 params]
        - cnn_wide  : Conv2d(1->16, 3x3, pad=0)-> 2x2x16 (64)  -> Linear(64->4)   [420 params]
        - cnn_2x2   : Conv2d(1->16, 2x2, pad=0)-> 3x3x16 (144) -> Linear(144->4)  [660 params]
        - mlp_2layer: Flatten(16) -> Linear(16->32) -> ReLU    -> Linear(32->4)   [676 params]
    """

    def __init__(
        self,
        arch: str = DEFAULT_ARCH,
        use_bn: bool = True,
        num_classes: int = NUM_CLASSES,
    ) -> None:
        super().__init__()
        spec = get_arch_spec(arch)
        self.arch = arch
        self.kind = str(spec["kind"])
        self.use_bn = use_bn
        self.img_size = IMG_SIZE
        self.in_channels = IN_CHANNELS
        self.conv_padding = 0

        l1_out = int(spec["l1_out"])  # type: ignore[arg-type]
        kernel_size = int(spec["kernel_size"])  # type: ignore[arg-type]
        fc_in = int(spec["fc_in"])  # type: ignore[arg-type]

        if self.kind == "cnn":
            self.l1: nn.Module = nn.Conv2d(
                IN_CHANNELS, l1_out, kernel_size=kernel_size, stride=1, padding=0, bias=True
            )
            self.bn1: nn.Module = nn.BatchNorm2d(l1_out) if use_bn else nn.Identity()
        else:
            self.l1 = nn.Linear(IMG_SIZE * IMG_SIZE, l1_out, bias=True)
            self.bn1 = nn.BatchNorm1d(l1_out) if use_bn else nn.Identity()

        self.fc1 = nn.Linear(fc_in, num_classes, bias=True)

    def forward_with_intermediates(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Run forward pass and return logits along with intermediate layer activations."""
        if self.kind == "cnn":
            l1_act = F.relu(self.bn1(self.l1(x)))
            flat = l1_act.flatten(start_dim=1)
        else:
            l1_act = F.relu(self.bn1(self.l1(x.flatten(start_dim=1))))
            flat = l1_act
        logits = self.fc1(flat)

        intermediates = {
            "l1": l1_act,
            "flatten": flat,
            "logits": logits,
        }
        return logits, intermediates

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Standard forward pass returning raw class logits."""
        logits, _ = self.forward_with_intermediates(x)
        return logits


def _fold_layer_and_bn(
    layer: nn.Conv2d | nn.Linear, bn: nn.BatchNorm2d | nn.BatchNorm1d
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fold BatchNorm parameters algebraically into preceding Conv2d or Linear weights and bias."""
    if layer.bias is None:
        bias = torch.zeros(
            layer.weight.shape[0], device=layer.weight.device, dtype=layer.weight.dtype
        )
    else:
        bias = layer.bias

    inv_std = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    view_shape = (-1, 1, 1, 1) if isinstance(layer, nn.Conv2d) else (-1, 1)
    w_folded = layer.weight * inv_std.view(*view_shape)
    b_folded = bn.bias + (bias - bn.running_mean) * inv_std
    return w_folded.detach().clone(), b_folded.detach().clone()


@torch.no_grad()
def fold_batchnorm(model: TinyCNN) -> TinyCNN:
    """Return an inference-only TinyCNN(use_bn=False) with BatchNorm folded into Layer 1."""
    model_eval = copy.deepcopy(model).eval()
    device = next(model_eval.parameters()).device

    folded = TinyCNN(
        arch=model_eval.arch,
        use_bn=False,
        num_classes=model_eval.fc1.out_features,
    ).to(device)
    folded.eval()

    if model_eval.use_bn:
        w1, b1 = _fold_layer_and_bn(model_eval.l1, model_eval.bn1)  # type: ignore[arg-type]
    else:
        w1 = model_eval.l1.weight.detach().clone()  # type: ignore[union-attr]
        b1 = model_eval.l1.bias.detach().clone()  # type: ignore[union-attr]

    folded.l1.weight.copy_(w1)  # type: ignore[union-attr]
    folded.l1.bias.copy_(b1)  # type: ignore[union-attr]
    folded.fc1.weight.copy_(model_eval.fc1.weight.detach().clone())
    folded.fc1.bias.copy_(model_eval.fc1.bias.detach().clone())

    return folded


def count_parameters(model: nn.Module) -> int:
    """Count total trainable/stored scalar parameters in a model."""
    return sum(int(p.numel()) for p in model.parameters())
