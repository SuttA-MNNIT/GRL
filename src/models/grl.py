"""
Gradient Reversal Layer (GRL) and Dynamic Adaptation Factor Scheduler.
Implements autograd gradient sign inversion and progressive schedule factor.
"""

import numpy as np
import torch
import torch.nn as nn
from torch.autograd import Function


class GradientReversalFunction(Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, alpha: float) -> torch.Tensor:
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        output = grad_output.neg() * ctx.alpha
        return output, None


class GradientReversalLayer(nn.Module):
    def __init__(self, alpha: float = 1.0):
        super(GradientReversalLayer, self).__init__()
        self.alpha = alpha

    def forward(self, x: torch.Tensor, alpha: float = None) -> torch.Tensor:
        if alpha is None:
            alpha = self.alpha
        return GradientReversalFunction.apply(x, alpha)


def compute_adaptation_factor(progress: float) -> float:
    """
    Computes dynamic lambda adaptation factor according to:
    lambda = 2 / (1 + exp(-10 * progress)) - 1
    where progress is in [0.0, 1.0] (e.g. current_epoch / max_epochs).
    """
    p = np.clip(progress, 0.0, 1.0)
    return float(2.0 / (1.0 + np.exp(-10.0 * p)) - 1.0)
