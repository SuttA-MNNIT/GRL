"""
Loss Functions for Domain Generalization and Robust Sensing.
Includes:
- Standard Cross-Entropy Task Loss
- Domain Adversarial Loss
- Deep CORAL Covariance Alignment Loss
- Maximum Mean Discrepancy (MMD) Loss
"""

import torch
import torch.nn as nn


def coral_loss(source_features: torch.Tensor, target_features: torch.Tensor) -> torch.Tensor:
    """
    Computes Deep CORAL loss (distance between second-order feature covariance matrices).
    Ref: Sun & Saenko, "Deep CORAL: Correlation Alignment for Deep Domain Adaptation", ECCV 2016.
    """
    d = source_features.size(1)

    # Source covariance
    n_s = source_features.size(0)
    source_mean = torch.mean(source_features, dim=0, keepdim=True)
    source_centered = source_features - source_mean
    cov_s = torch.matmul(source_centered.t(), source_centered) / (n_s - 1 + 1e-8)

    # Target covariance
    n_t = target_features.size(0)
    target_mean = torch.mean(target_features, dim=0, keepdim=True)
    target_centered = target_features - target_mean
    cov_t = torch.matmul(target_centered.t(), target_centered) / (n_t - 1 + 1e-8)

    # Frobenius norm squared
    loss = torch.sum((cov_s - cov_t) ** 2) / (4.0 * (d ** 2) + 1e-8)
    return loss


def mmd_loss(source_features: torch.Tensor, target_features: torch.Tensor, gamma: float = 1.0) -> torch.Tensor:
    """
    Computes Maximum Mean Discrepancy (MMD) with Gaussian RBF kernel.
    """
    def rbf_kernel(x1, x2):
        dist_sq = torch.cdist(x1, x2, p=2) ** 2
        return torch.exp(-gamma * dist_sq)

    k_ss = rbf_kernel(source_features, source_features)
    k_tt = rbf_kernel(target_features, target_features)
    k_st = rbf_kernel(source_features, target_features)

    return torch.mean(k_ss) + torch.mean(k_tt) - 2.0 * torch.mean(k_st)
