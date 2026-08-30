"""
Comprehensive Baseline Models Suite for LOS/NLOS Classification:
1. Handcrafted Statistical ML: SVM (RBF) & Random Forest (RF)
2. Spatial-Only 1D-CNN (no temporal LSTM)
3. Standard CNN-LSTM (ERM / No DG)
4. CNN-LSTM with Data Augmentation
5. CNN-LSTM with Deep CORAL Alignment
6. CNN-LSTM with MMD Alignment
"""

from typing import Tuple, List, Optional
import numpy as np
import scipy.stats as stats
import torch
import torch.nn as nn
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

from .proposed_model import SpatialCNN, TemporalLSTM, LabelPredictor


# -------------------------------------------------------------
# 1. Statistical Feature Extraction for Traditional ML
# -------------------------------------------------------------
def extract_handcrafted_features(X_tensors: np.ndarray) -> np.ndarray:
    """
    Lightweight, memory-safe statistical feature extraction:
    X_tensors: (N, T, Feature_Dim)
    Extracts 8 statistical moments per sample without high memory footprint.
    """
    N, T, F_dim = X_tensors.shape
    feats = np.zeros((N, 8), dtype=np.float32)

    for i in range(N):
        sample = X_tensors[i]  # (T, F_dim)
        m = float(np.mean(sample))
        s = float(np.std(sample)) + 1e-8

        t_mean = np.mean(sample, axis=0, keepdims=True)
        diff = sample - t_mean
        m2 = np.mean(diff ** 2, axis=0) + 1e-8
        m3 = np.mean(diff ** 3, axis=0)
        m4 = np.mean(diff ** 4, axis=0)

        skew = float(np.mean(m3 / (m2 ** 1.5)))
        kurt = float(np.mean((m4 / (m2 ** 2)) - 3.0))
        pwr = float(np.mean(sample ** 2))
        pk = float(np.max(np.abs(sample)))
        papr = float(pk / s)
        drange = float(np.max(sample) - np.min(sample))
        s_var = float(np.mean(np.var(sample, axis=1)))

        feats[i] = [m, s, kurt, skew, pwr, papr, drange, s_var]

    return feats


# -------------------------------------------------------------
# 2. Spatial-Only 1D-CNN (Ablation / Baseline)
# -------------------------------------------------------------
class SpatialOnlyCNN(nn.Module):
    """
    1D-CNN operating without temporal LSTM gating (temporal average pooling).
    """

    def __init__(
        self,
        in_channels: int = 6,
        num_subcarriers: int = 256,
        spatial_dim: int = 64,
        num_classes: int = 2,
    ):
        super(SpatialOnlyCNN, self).__init__()
        self.in_channels = in_channels
        self.num_subcarriers = num_subcarriers
        self.spatial_cnn = SpatialCNN(
            in_channels=in_channels,
            num_subcarriers=num_subcarriers,
            out_dim=spatial_dim,
        )
        self.classifier = nn.Sequential(
            nn.Linear(spatial_dim, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes),
        )

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        B, T, F_dim = x.shape
        x_reshaped = x.view(B * T, self.in_channels, self.num_subcarriers)
        z_spatial = self.spatial_cnn(x_reshaped)  # (B * T, spatial_dim)
        z_seq = z_spatial.view(B, T, -1)
        # Average pooling across time sequence
        h_pool = torch.mean(z_seq, dim=1)  # (B, spatial_dim)
        return h_pool

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        features = self.extract_features(x)
        logits = self.classifier(features)
        return logits, features


# -------------------------------------------------------------
# 3. Standard CNN-LSTM (No DG / ERM)
# -------------------------------------------------------------
class StandardCNNLSTM(nn.Module):
    """
    Standard CNN-LSTM trained with Empirical Risk Minimization (no domain generalization).
    """

    def __init__(
        self,
        in_channels: int = 6,
        num_subcarriers: int = 256,
        spatial_dim: int = 64,
        lstm_hidden_dim: int = 128,
        lstm_layers: int = 2,
        lstm_dropout: float = 0.3,
        num_classes: int = 2,
        fc_dropout: float = 0.2,
    ):
        super(StandardCNNLSTM, self).__init__()
        self.in_channels = in_channels
        self.num_subcarriers = num_subcarriers
        self.spatial_cnn = SpatialCNN(
            in_channels=in_channels,
            num_subcarriers=num_subcarriers,
            out_dim=spatial_dim,
        )
        self.temporal_lstm = TemporalLSTM(
            input_dim=spatial_dim,
            hidden_dim=lstm_hidden_dim,
            num_layers=lstm_layers,
            dropout=lstm_dropout,
        )
        self.label_predictor = LabelPredictor(
            in_dim=lstm_hidden_dim,
            hidden_dim=64,
            num_classes=num_classes,
            dropout=fc_dropout,
        )

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        B, T, F_dim = x.shape
        x_reshaped = x.view(B * T, self.in_channels, self.num_subcarriers)
        z_spatial = self.spatial_cnn(x_reshaped)
        z_seq = z_spatial.view(B, T, -1)
        h_final = self.temporal_lstm(z_seq)
        return h_final

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        features = self.extract_features(x)
        logits = self.label_predictor(features)
        return logits, features


# (RF-Transformer removed from baselines)
