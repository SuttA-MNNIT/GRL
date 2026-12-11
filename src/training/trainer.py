"""
A100 GPU-Accelerated Trainers for Source-Only Domain Generalization (DG) and Baselines.
Supports:
- Native A100 BF16 mixed precision + TF32 acceleration
- Source-validation checkpoint selection (zero target data touched)
- Source-Only Multi-Source GRL (Proposed DG)
- Standard ERM, Input Data Augmentation
- True Pairwise Multi-Source Deep CORAL (DG) and MMD (DG)
- Style Randomization (WiSR-style RF-DG baseline)
"""

import copy
from typing import Dict, Tuple, List, Optional
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score
from ..models.grl import compute_adaptation_factor
from ..models.losses import coral_loss, mmd_loss
from .utils import get_amp_context


def _eval_source_val_f1(model: nn.Module, val_loader, device: torch.device, use_amp: bool = True) -> float:
    model.eval()
    preds_all, trues_all = [], []
    amp_ctx, _ = get_amp_context(device, enabled=use_amp)
    with torch.no_grad():
        for x_b, y_b, _ in val_loader:
            if x_b.device != device:
                x_b = x_b.to(device, non_blocking=True)
            with amp_ctx:
                res = model(x_b)
            logits = res[0]
            preds_all.append(torch.argmax(logits, dim=1).cpu().numpy())
            trues_all.append(y_b.cpu().numpy())
    return float(f1_score(np.concatenate(trues_all), np.concatenate(preds_all), average="macro", zero_division=0))


def _pairwise_source_loss(features: torch.Tensor, domain_ids: torch.Tensor, loss_fn) -> torch.Tensor:
    """Computes mean pairwise alignment loss across all M*(M-1)/2 source domain pairs."""
    unique_domains = torch.unique(domain_ids)
    pair_losses = []
    for i in range(len(unique_domains)):
        for j in range(i + 1, len(unique_domains)):
            f_i = features[domain_ids == unique_domains[i]]
            f_j = features[domain_ids == unique_domains[j]]
            if f_i.size(0) > 1 and f_j.size(0) > 1:
                pair_losses.append(loss_fn(f_i, f_j))
    if not pair_losses:
        return torch.tensor(0.0, device=features.device)
    return torch.stack(pair_losses).mean()


def _step_optimizer(loss, model, optimizer, scaler=None):
    if scaler is not None:
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        scaler.step(optimizer)
        scaler.update()
    else:
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()


def train_proposed_dann(
    model: nn.Module,
    train_loader: DataLoader,
    num_epochs: int = 50,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    device: torch.device = torch.device("cpu"),
    val_loader: Optional[DataLoader] = None,
    use_amp: bool = True,
    verbose: bool = False,
) -> Dict[str, List[float]]:
    """
    Trains the source-only Domain-Adversarial DG model using progressive gradient reversal.
    Domain discriminator predicts ONLY among the M labeled source domains; zero target
    samples enter training or validation.
    """
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    criterion_task = nn.CrossEntropyLoss()
    criterion_domain = nn.CrossEntropyLoss()
    amp_ctx, scaler = get_amp_context(device, enabled=use_amp)

    history = {"task_loss": [], "domain_loss": [], "total_loss": [], "val_f1": []}
    best_val_f1 = -1.0
    best_state = None

    for epoch in range(1, num_epochs + 1):
        model.train()
        progress = epoch / float(num_epochs)
        grl_alpha = compute_adaptation_factor(progress)
        ep_t, ep_d, ep_tot, n_b = 0.0, 0.0, 0.0, 0

        for x_b, y_b, d_b in train_loader:
            if x_b.device != device:
                x_b = x_b.to(device, non_blocking=True)
                y_b = y_b.to(device, non_blocking=True)
                d_b = d_b.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with amp_ctx:
                task_logits, domain_logits, _ = model(x_b, grl_alpha=grl_alpha)
                loss_y = criterion_task(task_logits, y_b)
                loss_d = criterion_domain(domain_logits, d_b)
                total_loss = loss_y + loss_d

            _step_optimizer(total_loss, model, optimizer, scaler)
            ep_t += loss_y.item()
            ep_d += loss_d.item()
            ep_tot += total_loss.item()
            n_b += 1

        scheduler.step()
        history["task_loss"].append(ep_t / max(n_b, 1))
        history["domain_loss"].append(ep_d / max(n_b, 1))
        history["total_loss"].append(ep_tot / max(n_b, 1))

        if val_loader is not None and (epoch % 5 == 0 or epoch == num_epochs):
            vf1 = _eval_source_val_f1(model, val_loader, device, use_amp=use_amp)
            history["val_f1"].append(vf1)
            # Only checkpoint after warm-up of GRL schedule (epoch >= num_epochs // 4)
            if epoch >= max(1, num_epochs // 4) and vf1 >= best_val_f1:
                best_val_f1 = vf1
                best_state = copy.deepcopy(model.state_dict())

        if verbose and (epoch % 10 == 0 or epoch == num_epochs):
            print(f"Epoch [{epoch}/{num_epochs}] Task={history['task_loss'][-1]:.4f} Dom={history['domain_loss'][-1]:.4f} Lambda={grl_alpha:.3f}")

    if best_state is not None:
        model.load_state_dict(best_state)
    return history


def train_standard_model(
    model: nn.Module,
    train_loader: DataLoader,
    num_epochs: int = 50,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    device: torch.device = torch.device("cpu"),
    val_loader: Optional[DataLoader] = None,
    use_amp: bool = True,
    verbose: bool = False,
) -> Dict[str, List[float]]:
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    criterion = nn.CrossEntropyLoss()
    amp_ctx, scaler = get_amp_context(device, enabled=use_amp)

    history = {"loss": [], "val_f1": []}
    best_val_f1, best_state = -1.0, None

    for epoch in range(1, num_epochs + 1):
        model.train()
        ep_loss, n_b = 0.0, 0
        for x_b, y_b, _ in train_loader:
            if x_b.device != device:
                x_b = x_b.to(device, non_blocking=True)
                y_b = y_b.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with amp_ctx:
                logits, _ = model(x_b)
                loss = criterion(logits, y_b)
            _step_optimizer(loss, model, optimizer, scaler)
            ep_loss += loss.item()
            n_b += 1
        scheduler.step()
        history["loss"].append(ep_loss / max(n_b, 1))
        if val_loader is not None and (epoch % 5 == 0 or epoch == num_epochs):
            vf1 = _eval_source_val_f1(model, val_loader, device, use_amp=use_amp)
            history["val_f1"].append(vf1)
            if vf1 >= best_val_f1:
                best_val_f1 = vf1
                best_state = copy.deepcopy(model.state_dict())

    if best_state is not None:
        model.load_state_dict(best_state)
    return history


def train_data_aug_model(
    model: nn.Module,
    train_loader: DataLoader,
    num_epochs: int = 50,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    device: torch.device = torch.device("cpu"),
    val_loader: Optional[DataLoader] = None,
    use_amp: bool = True,
    verbose: bool = False,
) -> Dict[str, List[float]]:
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    criterion = nn.CrossEntropyLoss()
    amp_ctx, scaler = get_amp_context(device, enabled=use_amp)

    history = {"loss": [], "val_f1": []}
    best_val_f1, best_state = -1.0, None

    for epoch in range(1, num_epochs + 1):
        model.train()
        ep_loss, n_b = 0.0, 0
        for x_b, y_b, _ in train_loader:
            if x_b.device != device:
                x_b = x_b.to(device, non_blocking=True)
                y_b = y_b.to(device, non_blocking=True)
            noise = torch.randn_like(x_b) * 0.08
            mask = (torch.rand_like(x_b) > 0.05).to(x_b.dtype)
            x_aug = (x_b + noise) * mask
            optimizer.zero_grad(set_to_none=True)
            with amp_ctx:
                logits, _ = model(x_aug)
                loss = criterion(logits, y_b)
            _step_optimizer(loss, model, optimizer, scaler)
            ep_loss += loss.item()
            n_b += 1
        scheduler.step()
        history["loss"].append(ep_loss / max(n_b, 1))
        if val_loader is not None and (epoch % 5 == 0 or epoch == num_epochs):
            vf1 = _eval_source_val_f1(model, val_loader, device, use_amp=use_amp)
            history["val_f1"].append(vf1)
            if vf1 >= best_val_f1:
                best_val_f1 = vf1
                best_state = copy.deepcopy(model.state_dict())

    if best_state is not None:
        model.load_state_dict(best_state)
    return history


def train_style_rand_model(
    model: nn.Module,
    train_loader: DataLoader,
    num_epochs: int = 50,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    mix_prob: float = 0.5,
    alpha: float = 0.3,
    device: torch.device = torch.device("cpu"),
    val_loader: Optional[DataLoader] = None,
    use_amp: bool = True,
    verbose: bool = False,
) -> Dict[str, List[float]]:
    """
    RF Style Randomization (instance style-mixing DG baseline): mixes per-sample channel-wise
    mean/std statistics across random source instances in each mini-batch (source-only training).
    """
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    criterion = nn.CrossEntropyLoss()
    amp_ctx, scaler = get_amp_context(device, enabled=use_amp)

    history = {"loss": [], "val_f1": []}
    best_val_f1, best_state = -1.0, None

    for epoch in range(1, num_epochs + 1):
        model.train()
        ep_loss, n_b = 0.0, 0
        for x_b, y_b, _ in train_loader:
            if x_b.device != device:
                x_b = x_b.to(device, non_blocking=True)
                y_b = y_b.to(device, non_blocking=True)
            if torch.rand(1).item() < mix_prob and x_b.size(0) > 1:
                # Instance style mixing along temporal dimension (B, T, D)
                mu = x_b.mean(dim=1, keepdim=True)
                sig = x_b.std(dim=1, keepdim=True) + 1e-6
                x_norm = (x_b - mu) / sig
                perm = torch.randperm(x_b.size(0), device=device)
                lam = torch.distributions.Beta(alpha, alpha).sample((x_b.size(0), 1, 1)).to(device=device, dtype=x_b.dtype)
                mu_mix = lam * mu + (1.0 - lam) * mu[perm]
                sig_mix = lam * sig + (1.0 - lam) * sig[perm]
                x_in = x_norm * sig_mix + mu_mix
            else:
                x_in = x_b
            optimizer.zero_grad(set_to_none=True)
            with amp_ctx:
                logits, _ = model(x_in)
                loss = criterion(logits, y_b)
            _step_optimizer(loss, model, optimizer, scaler)
            ep_loss += loss.item()
            n_b += 1
        scheduler.step()
        history["loss"].append(ep_loss / max(n_b, 1))
        if val_loader is not None and (epoch % 5 == 0 or epoch == num_epochs):
            vf1 = _eval_source_val_f1(model, val_loader, device, use_amp=use_amp)
            history["val_f1"].append(vf1)
            if vf1 >= best_val_f1:
                best_val_f1 = vf1
                best_state = copy.deepcopy(model.state_dict())

    if best_state is not None:
        model.load_state_dict(best_state)
    return history


def train_coral_model(
    model: nn.Module,
    train_loader: DataLoader,
    num_epochs: int = 50,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    coral_weight: float = 0.5,
    device: torch.device = torch.device("cpu"),
    val_loader: Optional[DataLoader] = None,
    use_amp: bool = True,
    verbose: bool = False,
) -> Dict[str, List[float]]:
    """Multi-source DG Deep CORAL: aligns second-order covariances across all source domain pairs."""
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    criterion = nn.CrossEntropyLoss()
    amp_ctx, scaler = get_amp_context(device, enabled=use_amp)

    history = {"loss": [], "val_f1": []}
    best_val_f1, best_state = -1.0, None

    for epoch in range(1, num_epochs + 1):
        model.train()
        ep_loss, n_b = 0.0, 0
        for x_b, y_b, d_b in train_loader:
            if x_b.device != device:
                x_b = x_b.to(device, non_blocking=True)
                y_b = y_b.to(device, non_blocking=True)
                d_b = d_b.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with amp_ctx:
                logits, features = model(x_b)
                task_loss = criterion(logits, y_b)
                c_loss = _pairwise_source_loss(features.float(), d_b, coral_loss)
                total_loss = task_loss + coral_weight * c_loss
            _step_optimizer(total_loss, model, optimizer, scaler)
            ep_loss += total_loss.item()
            n_b += 1
        scheduler.step()
        history["loss"].append(ep_loss / max(n_b, 1))
        if val_loader is not None and (epoch % 5 == 0 or epoch == num_epochs):
            vf1 = _eval_source_val_f1(model, val_loader, device, use_amp=use_amp)
            history["val_f1"].append(vf1)
            if vf1 >= best_val_f1:
                best_val_f1 = vf1
                best_state = copy.deepcopy(model.state_dict())

    if best_state is not None:
        model.load_state_dict(best_state)
    return history


def train_mmd_model(
    model: nn.Module,
    train_loader: DataLoader,
    num_epochs: int = 50,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    mmd_weight: float = 0.5,
    device: torch.device = torch.device("cpu"),
    val_loader: Optional[DataLoader] = None,
    use_amp: bool = True,
    verbose: bool = False,
) -> Dict[str, List[float]]:
    """Multi-source DG MMD: aligns RBF-kernel feature distributions across all source domain pairs."""
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    criterion = nn.CrossEntropyLoss()
    amp_ctx, scaler = get_amp_context(device, enabled=use_amp)

    history = {"loss": [], "val_f1": []}
    best_val_f1, best_state = -1.0, None

    for epoch in range(1, num_epochs + 1):
        model.train()
        ep_loss, n_b = 0.0, 0
        for x_b, y_b, d_b in train_loader:
            if x_b.device != device:
                x_b = x_b.to(device, non_blocking=True)
                y_b = y_b.to(device, non_blocking=True)
                d_b = d_b.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with amp_ctx:
                logits, features = model(x_b)
                task_loss = criterion(logits, y_b)
                m_loss = _pairwise_source_loss(features.float(), d_b, mmd_loss)
                total_loss = task_loss + mmd_weight * m_loss
            _step_optimizer(total_loss, model, optimizer, scaler)
            ep_loss += total_loss.item()
            n_b += 1
        scheduler.step()
        history["loss"].append(ep_loss / max(n_b, 1))
        if val_loader is not None and (epoch % 5 == 0 or epoch == num_epochs):
            vf1 = _eval_source_val_f1(model, val_loader, device, use_amp=use_amp)
            history["val_f1"].append(vf1)
            if vf1 >= best_val_f1:
                best_val_f1 = vf1
                best_state = copy.deepcopy(model.state_dict())

    if best_state is not None:
        model.load_state_dict(best_state)
    return history


def evaluate_model(
    model: nn.Module,
    test_loader,
    device: torch.device = torch.device("cpu"),
    use_amp: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    all_y_true, all_y_pred, all_y_prob, all_embeddings = [], [], [], []
    amp_ctx, _ = get_amp_context(device, enabled=use_amp)
    with torch.no_grad():
        for x_b, y_b, _ in test_loader:
            if x_b.device != device:
                x_b = x_b.to(device, non_blocking=True)
            with amp_ctx:
                res = model(x_b)
            if len(res) == 3:
                logits, _, features = res
            else:
                logits, features = res
            probs = torch.softmax(logits.float(), dim=1)[:, 1]
            preds = torch.argmax(logits, dim=1)
            all_y_true.append(y_b.cpu().numpy())
            all_y_pred.append(preds.cpu().numpy())
            all_y_prob.append(probs.cpu().numpy())
            all_embeddings.append(features.float().cpu().numpy())
    return (
        np.concatenate(all_y_true),
        np.concatenate(all_y_pred),
        np.concatenate(all_y_prob),
        np.concatenate(all_embeddings, axis=0),
    )


def evaluate_domain_discriminator(
    model: nn.Module,
    source_val_loader,
    device: torch.device = torch.device("cpu"),
    use_amp: bool = True,
) -> float:
    """Evaluates source-domain discriminator accuracy (closer to 1/M = 33.3% indicates stronger domain confusion)."""
    model.eval()
    preds_all, doms_all = [], []
    amp_ctx, _ = get_amp_context(device, enabled=use_amp)
    with torch.no_grad():
        for x_b, _, d_b in source_val_loader:
            if x_b.device != device:
                x_b = x_b.to(device, non_blocking=True)
            with amp_ctx:
                _, dom_logits, _ = model(x_b, grl_alpha=1.0)
            preds_all.append(torch.argmax(dom_logits, dim=1).cpu().numpy())
            doms_all.append(d_b.cpu().numpy())
    return float(np.mean(np.concatenate(preds_all) == np.concatenate(doms_all)))
