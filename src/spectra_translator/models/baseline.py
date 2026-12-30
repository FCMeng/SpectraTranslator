from __future__ import annotations

import math
from typing import Iterable

import torch
from torch import nn


class Squareplus(nn.Module):
    def __init__(self, b: float = 1e-4):
        super().__init__()
        self.b = b

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return 0.5 * (x + torch.sqrt(x * x + self.b))


def build_output_activation(name: str) -> nn.Module:
    if name == "squareplus":
        return Squareplus()
    if name == "softplus":
        return nn.Softplus()
    if name == "relu":
        return nn.ReLU()
    if name == "sigmoid":
        return nn.Sigmoid()
    if name in {"identity", "none"}:
        return nn.Identity()
    raise ValueError(f"Unknown output_activation: {name}")


def inverse_softplus(value: float, minimum: float = 1e-8) -> float:
    """Return a stable inverse Softplus value for decoder-bias initialization."""
    value = max(float(value), minimum)
    if value > 20.0:
        return value
    return math.log(math.expm1(value))


def initialize_output_bias(model: nn.Module, target_mean: float) -> int:
    """Initialize each terminal spectrum decoder bias to the target-spectrum mean."""
    bias_value = inverse_softplus(target_mean)
    initialized = 0
    for module in model.modules():
        patch = getattr(module, "patch", None)
        out = getattr(patch, "out", None)
        if isinstance(out, nn.Linear) and out.bias is not None:
            nn.init.constant_(out.bias, bias_value)
            initialized += int(out.bias.numel())
    if initialized:
        return initialized
    linear_layers = [module for module in model.modules() if isinstance(module, nn.Linear) and module.bias is not None]
    if linear_layers:
        nn.init.constant_(linear_layers[-1].bias, bias_value)
        initialized = int(linear_layers[-1].bias.numel())
    return initialized


class MLP(nn.Module):
    def __init__(self, in_dim: int, hidden: Iterable[int], out_dim: int | None = None, dropout: float = 0.0):
        super().__init__()
        dims = [in_dim, *list(hidden)]
        layers: list[nn.Module] = []
        for left, right in zip(dims, dims[1:]):
            layers.extend([nn.Linear(left, right), nn.GELU(), nn.Dropout(dropout)])
        if out_dim is not None:
            layers.append(nn.Linear(dims[-1], out_dim))
            self.out_dim = out_dim
        else:
            self.out_dim = dims[-1]
        self.net = nn.Sequential(*layers) if layers else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
