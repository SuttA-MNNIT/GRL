import gc
from typing import Dict, Tuple, List, Optional
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from ..models.grl import compute_adaptation_factor
from ..models.losses import coral_loss, mmd_loss


def train_proposed_dann(
    model: nn.Module,
    train_loader: DataLoader,
    num_epochs: int = 25,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    device: torch.device = torch.device("cpu"),
    verbose: bool = False,
) -> Dict[str, List[float]]:
    """
    Trains the proposed CNN-LSTM DANN architecture using Algorithm 1.
    """
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    
    criterion_task = nn.CrossEntropyLoss()
    criterion_domain = nn.CrossEntropyLoss()

    history = {"task_loss": [], "domain_loss": [], "total_loss": []}

    for epoch in range(1, num_epochs + 1):
        model.train()
        progress = epoch / float(num_epochs)
        grl_alpha = compute_adaptation_factor(progress)

        epoch_task_loss = 0.0
        epoch_dom_loss = 0.0
        epoch_total_loss = 0.0
        total_batches = 0

        for x_b, y_b, d_b in train_loader:
            x_b = x_b.to(device)
            y_b = y_b.to(device)
            d_b = d_b.to(device)

            optimizer.zero_grad()

            task_logits, domain_logits, _ = model(x_b, grl_alpha=grl_alpha)

            loss_y = criterion_task(task_logits, y_b)
            loss_d = criterion_domain(domain_logits, d_b)
            total_loss = loss_y + loss_d

            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            epoch_task_loss += loss_y.item()
            epoch_dom_loss += loss_d.item()
            epoch_total_loss += total_loss.item()
            total_batches += 1

        scheduler.step()

        avg_task = epoch_task_loss / max(total_batches, 1)
        avg_dom = epoch_dom_loss / max(total_batches, 1)
        avg_total = epoch_total_loss / max(total_batches, 1)

        history["task_loss"].append(avg_task)
        history["domain_loss"].append(avg_dom)
        history["total_loss"].append(avg_total)

        if verbose and (epoch % 5 == 0 or epoch == num_epochs):
            print(f"Epoch [{epoch}/{num_epochs}] - Task Loss: {avg_task:.4f}, Domain Loss: {avg_dom:.4f}, Lambda: {grl_alpha:.3f}")

    return history


def train_standard_model(
    model: nn.Module,
    train_loader: DataLoader,
    num_epochs: int = 35,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    device: torch.device = torch.device("cpu"),
    verbose: bool = False,
) -> Dict[str, List[float]]:
    """
    Standard Empirical Risk Minimization (ERM) training for baseline models.
    """
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    criterion = nn.CrossEntropyLoss()

    history = {"loss": []}

    for epoch in range(1, num_epochs + 1):
        model.train()
        epoch_loss = 0.0
        total_batches = 0

        for x_b, y_b, _ in train_loader:
            x_b = x_b.to(device)
            y_b = y_b.to(device)

            optimizer.zero_grad()
            logits, _ = model(x_b)
            loss = criterion(logits, y_b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            epoch_loss += loss.item()
            total_batches += 1

        scheduler.step()
        avg_loss = epoch_loss / max(total_batches, 1)
        history["loss"].append(avg_loss)

        if verbose and (epoch % 5 == 0 or epoch == num_epochs):
            print(f"Epoch [{epoch}/{num_epochs}] - Train Loss: {avg_loss:.4f}", flush=True)

    return history


def train_data_aug_model(
    model: nn.Module,
    train_loader: DataLoader,
    num_epochs: int = 35,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    device: torch.device = torch.device("cpu"),
    verbose: bool = False,
) -> Dict[str, List[float]]:
    """
    Trains CNN-LSTM with on-the-fly CSI data augmentations:
    - Gaussian jitter noise
    - Random subcarrier dropout / masking
    - Phase scaling perturbation
    """
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    criterion = nn.CrossEntropyLoss()

    history = {"loss": []}

    for epoch in range(1, num_epochs + 1):
        model.train()
        epoch_loss = 0.0
        total_batches = 0

        for x_b, y_b, _ in train_loader:
            # Apply data augmentation
            noise = torch.randn_like(x_b) * 0.08
            mask = (torch.rand_like(x_b) > 0.05).float()
            x_aug = (x_b + noise) * mask

            x_aug = x_aug.to(device)
            y_b = y_b.to(device)

            optimizer.zero_grad()
            logits, _ = model(x_aug)
            loss = criterion(logits, y_b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            epoch_loss += loss.item()
            total_batches += 1

        scheduler.step()
        avg_loss = epoch_loss / max(total_batches, 1)
        history["loss"].append(avg_loss)

    return history


def train_coral_model(
    model: nn.Module,
    train_loader: DataLoader,
    num_epochs: int = 35,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    coral_weight: float = 0.5,
    device: torch.device = torch.device("cpu"),
    verbose: bool = False,
) -> Dict[str, List[float]]:
    """
    Trains CNN-LSTM with Deep CORAL covariance alignment loss between source domains.
    """
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    criterion = nn.CrossEntropyLoss()

    history = {"loss": []}

    for epoch in range(1, num_epochs + 1):
        model.train()
        epoch_loss = 0.0
        total_batches = 0

        for x_b, y_b, d_b in train_loader:
            x_b = x_b.to(device)
            y_b = y_b.to(device)

            optimizer.zero_grad()
            logits, features = model(x_b)
            task_loss = criterion(logits, y_b)

            # Split features by domain
            d0_mask = (d_b == 0)
            d1_mask = (d_b != 0)

            if torch.sum(d0_mask) > 1 and torch.sum(d1_mask) > 1:
                feat_d0 = features[d0_mask]
                feat_d1 = features[d1_mask]
                c_loss = coral_loss(feat_d0, feat_d1)
            else:
                c_loss = torch.tensor(0.0, device=device)

            total_loss = task_loss + coral_weight * c_loss
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            epoch_loss += total_loss.item()
            total_batches += 1

        scheduler.step()
        avg_loss = epoch_loss / max(total_batches, 1)
        history["loss"].append(avg_loss)

    return history


def train_mmd_model(
    model: nn.Module,
    train_loader: DataLoader,
    num_epochs: int = 35,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    mmd_weight: float = 0.5,
    device: torch.device = torch.device("cpu"),
    verbose: bool = False,
) -> Dict[str, List[float]]:
    """
    Trains CNN-LSTM with Maximum Mean Discrepancy (MMD) feature alignment loss.
    """
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    criterion = nn.CrossEntropyLoss()

    history = {"loss": []}

    for epoch in range(1, num_epochs + 1):
        model.train()
        epoch_loss = 0.0
        total_batches = 0

        for x_b, y_b, d_b in train_loader:
            x_b = x_b.to(device)
            y_b = y_b.to(device)

            optimizer.zero_grad()
            logits, features = model(x_b)
            task_loss = criterion(logits, y_b)

            d0_mask = (d_b == 0)
            d1_mask = (d_b != 0)

            if torch.sum(d0_mask) > 1 and torch.sum(d1_mask) > 1:
                feat_d0 = features[d0_mask]
                feat_d1 = features[d1_mask]
                m_loss = mmd_loss(feat_d0, feat_d1)
            else:
                m_loss = torch.tensor(0.0, device=device)

            total_loss = task_loss + mmd_weight * m_loss
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            epoch_loss += total_loss.item()
            total_batches += 1

        scheduler.step()
        avg_loss = epoch_loss / max(total_batches, 1)
        history["loss"].append(avg_loss)

    return history


def evaluate_model(
    model: nn.Module,
    test_loader: DataLoader,
    device: torch.device = torch.device("cpu"),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Evaluates model on test_loader.
    Returns:
        y_true: (N,) true labels
        y_pred: (N,) predicted classes
        y_prob: (N,) predicted NLOS probabilities
        embeddings: (N, D) latent feature vectors
    """
    model.eval()
    all_y_true = []
    all_y_pred = []
    all_y_prob = []
    all_embeddings = []

    with torch.no_grad():
        for x_b, y_b, _ in test_loader:
            x_b = x_b.to(device)

            # Check model output format
            res = model(x_b)
            if len(res) == 3:
                logits, _, features = res
            else:
                logits, features = res

            probs = torch.softmax(logits, dim=1)[:, 1]  # NLOS probability
            preds = torch.argmax(logits, dim=1)

            all_y_true.append(y_b.numpy())
            all_y_pred.append(preds.cpu().numpy())
            all_y_prob.append(probs.cpu().numpy())
            all_embeddings.append(features.cpu().numpy())

    return (
        np.concatenate(all_y_true),
        np.concatenate(all_y_pred),
        np.concatenate(all_y_prob),
        np.concatenate(all_embeddings, axis=0),
    )
