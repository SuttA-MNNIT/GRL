"""
Proposed Domain-Generalized CNN-LSTM Architecture with Gradient Reversal Layer (DANN).
Matches Table III and Section IV of the manuscript.
"""

from typing import Tuple, Optional
import torch
import torch.nn as nn
from .grl import GradientReversalLayer


class SpatialCNN(nn.Module):
    """
    1D-CNN operating on subcarriers of each temporal CSI slice.
    Extracts spatial-frequency correlation features Z^(t) in R^64.
    """

    def __init__(
        self,
        in_channels: int = 6,  # 2 * N_r * N_t (e.g. 2 * 3 * 1 = 6)
        num_subcarriers: int = 256,
        out_dim: int = 64,
    ):
        super(SpatialCNN, self).__init__()
        self.in_channels = in_channels
        self.num_subcarriers = num_subcarriers

        self.block1 = nn.Sequential(
            nn.Conv1d(
                in_channels=in_channels,
                out_channels=32,
                kernel_size=3,
                stride=1,
                padding=1,
            ),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),  # 256 -> 128
        )

        self.block2 = nn.Sequential(
            nn.Conv1d(
                in_channels=32,
                out_channels=64,
                kernel_size=3,
                stride=1,
                padding=1,
            ),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),  # 128 -> 64
        )

        self.adaptive_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(64, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B * T, in_channels, N_s) or (B, T, in_channels, N_s)
        Returns: (B * T, out_dim)
        """
        h = self.block1(x)
        h = self.block2(h)
        h = self.adaptive_pool(h).squeeze(-1)
        out = self.fc(h)
        return out


class TemporalLSTM(nn.Module):
    """
    2-Layer Stacked LSTM modeling temporal fading dynamics across sequence T.
    Extracts final hidden representation h^(T) in R^128.
    """

    def __init__(
        self,
        input_dim: int = 64,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.3,
    ):
        super(TemporalLSTM, self).__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

    def forward(self, z_seq: torch.Tensor) -> torch.Tensor:
        """
        z_seq: (B, T, input_dim)
        Returns: h_final: (B, hidden_dim)
        """
        lstm_out, (hn, cn) = self.lstm(z_seq)
        # Final time step hidden state
        h_final = lstm_out[:, -1, :]
        return h_final


class LabelPredictor(nn.Module):
    """
    Task Classifier (LOS vs NLOS).
    FC: 128 -> 64 -> ReLU -> Dropout -> 64 -> 2
    """

    def __init__(
        self,
        in_dim: int = 128,
        hidden_dim: int = 64,
        num_classes: int = 2,
        dropout: float = 0.2,
    ):
        super(LabelPredictor, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.net(h)


class DomainDiscriminator(nn.Module):
    """
    Domain Classifier attempting to predict source room origin.
    FC: 128 -> 64 -> ReLU -> 64 -> 32 -> ReLU -> 32 -> num_domains
    """

    def __init__(
        self,
        in_dim: int = 128,
        num_domains: int = 2,
    ):
        super(DomainDiscriminator, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, num_domains),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.net(h)


class DG_CNNLSTM_DANN(nn.Module):
    """
    Complete Proposed Domain-Generalized Spatio-Temporal Model with GRL.
    """

    def __init__(
        self,
        in_channels: int = 6,  # 2 * N_r * N_t
        num_subcarriers: int = 256,
        spatial_dim: int = 64,
        lstm_hidden_dim: int = 128,
        lstm_layers: int = 2,
        lstm_dropout: float = 0.3,
        num_classes: int = 2,
        num_domains: int = 2,
        fc_dropout: float = 0.2,
    ):
        super(DG_CNNLSTM_DANN, self).__init__()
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
        self.grl = GradientReversalLayer(alpha=1.0)
        self.domain_discriminator = DomainDiscriminator(
            in_dim=lstm_hidden_dim,
            num_domains=num_domains,
        )

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, T, Feature_Dim) where Feature_Dim = in_channels * num_subcarriers
        Returns: h_final in R^(B x lstm_hidden_dim)
        """
        B, T, F_dim = x.shape
        # Reshape to (B * T, in_channels, num_subcarriers)
        x_reshaped = x.view(B * T, self.in_channels, self.num_subcarriers)
        z_spatial = self.spatial_cnn(x_reshaped)  # (B * T, spatial_dim)
        z_seq = z_spatial.view(B, T, -1)  # (B, T, spatial_dim)
        h_final = self.temporal_lstm(z_seq)  # (B, lstm_hidden_dim)
        return h_final

    def forward(
        self, x: torch.Tensor, grl_alpha: Optional[float] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns:
            task_logits: (B, num_classes)
            domain_logits: (B, num_domains)
            features: (B, lstm_hidden_dim)
        """
        features = self.extract_features(x)
        task_logits = self.label_predictor(features)

        # Pass through GRL for adversarial domain discrimination
        reversed_features = self.grl(features, grl_alpha)
        domain_logits = self.domain_discriminator(reversed_features)

        return task_logits, domain_logits, features
