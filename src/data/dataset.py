"""
PyTorch Dataset and DataLoader Utilities for LODO and In-Domain Evaluation.
"""

from typing import Dict, List, Tuple, Optional
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


class CSIDataset(Dataset):
    """
    PyTorch Dataset containing preprocessed CSI temporal tensors, class labels, and domain IDs.
    """

    def __init__(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        domain_ids: Optional[np.ndarray] = None,
    ):
        """
        features: (N, T, Feature_Dim) float32
        labels: (N,) int64 (0=LOS, 1=NLOS)
        domain_ids: (N,) int64 (0, 1, ..., M-1)
        """
        self.features = torch.tensor(features, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.long)
        if domain_ids is not None:
            self.domain_ids = torch.tensor(domain_ids, dtype=torch.long)
        else:
            self.domain_ids = torch.zeros(len(labels), dtype=torch.long)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.features[idx], self.labels[idx], self.domain_ids[idx]


from torch.utils.data import Dataset, DataLoader, ConcatDataset


def create_lodo_dataloaders(
    domain_datasets: Dict[str, Tuple[np.ndarray, np.ndarray]],
    target_domain_name: str,
    batch_size: int = 16,
    num_workers: int = 0,
    shuffle_train: bool = True,
) -> Tuple[DataLoader, DataLoader, Dict[str, int]]:
    """
    Constructs memory-efficient LODO train and target test DataLoaders
    using ConcatDataset to eliminate memory copies.
    """
    source_datasets = []
    domain_id_map = {}
    current_d_id = 0

    for dom_name, (feat, lbl) in domain_datasets.items():
        if dom_name == target_domain_name:
            continue
        domain_id_map[dom_name] = current_d_id
        d_ids = np.full(len(lbl), current_d_id, dtype=np.int64)
        source_datasets.append(CSIDataset(feat, lbl, d_ids))
        current_d_id += 1

    train_dataset = ConcatDataset(source_datasets) if len(source_datasets) > 1 else source_datasets[0]

    # Target test domain
    test_X, test_y = domain_datasets[target_domain_name]
    test_d = np.full(len(test_y), current_d_id, dtype=np.int64)
    test_dataset = CSIDataset(test_X, test_y, test_d)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=shuffle_train,
        num_workers=num_workers,
        drop_last=True,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    return train_loader, test_loader, domain_id_map


def create_indomain_dataloaders(
    features: np.ndarray,
    labels: np.ndarray,
    train_ratio: float = 0.8,
    batch_size: int = 16,
    num_workers: int = 0,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader]:
    """
    Splits a single domain dataset into 80% train and 20% test for in-domain baseline evaluation.
    """
    rng = np.random.default_rng(seed)
    N = len(labels)
    indices = np.arange(N)
    rng.shuffle(indices)

    split_idx = int(N * train_ratio)
    train_idx, test_idx = indices[:split_idx], indices[split_idx:]

    train_dataset = CSIDataset(features[train_idx], labels[train_idx])
    test_dataset = CSIDataset(features[test_idx], labels[test_idx])

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        drop_last=True,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        drop_last=False,
    )

    return train_loader, test_loader
