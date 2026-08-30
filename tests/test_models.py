"""
Unit tests for Model Architectures and GRL backprop.
"""

import unittest
import torch
from src.models.grl import GradientReversalLayer, compute_adaptation_factor
from src.models.proposed_model import DG_CNNLSTM_DANN
from src.models.baselines import SpatialOnlyCNN, StandardCNNLSTM, RFTransformer


class TestModels(unittest.TestCase):
    def setUp(self):
        self.batch_size = 4
        self.time_steps = 100
        self.in_channels = 6
        self.num_subcarriers = 256
        self.feature_dim = self.in_channels * self.num_subcarriers  # 1536
        self.dummy_input = torch.randn(self.batch_size, self.time_steps, self.feature_dim)

    def test_grl_gradient_reversal(self):
        x = torch.tensor([2.0, -3.0], requires_grad=True)
        grl = GradientReversalLayer(alpha=1.5)
        y = grl(x)
        loss = torch.sum(y * 2.0)
        loss.backward()
        # dy/dx should be -1.5 * 2.0 = -3.0
        expected_grad = torch.tensor([-3.0, -3.0])
        self.assertTrue(torch.allclose(x.grad, expected_grad))

    def test_proposed_model_forward(self):
        model = DG_CNNLSTM_DANN(
            in_channels=self.in_channels,
            num_subcarriers=self.num_subcarriers,
            spatial_dim=64,
            lstm_hidden_dim=128,
            num_classes=2,
            num_domains=2,
        )
        task_logits, domain_logits, features = model(self.dummy_input, grl_alpha=0.5)
        self.assertEqual(task_logits.shape, (self.batch_size, 2))
        self.assertEqual(domain_logits.shape, (self.batch_size, 2))
        self.assertEqual(features.shape, (self.batch_size, 128))

    def test_baselines_forward(self):
        m_spatial = SpatialOnlyCNN(
            in_channels=self.in_channels,
            num_subcarriers=self.num_subcarriers,
            spatial_dim=64,
            num_classes=2,
        )
        logits, _ = m_spatial(self.dummy_input)
        self.assertEqual(logits.shape, (self.batch_size, 2))

        m_lstm = StandardCNNLSTM(
            in_channels=self.in_channels,
            num_subcarriers=self.num_subcarriers,
            spatial_dim=64,
            lstm_hidden_dim=128,
            num_classes=2,
        )
        logits, _ = m_lstm(self.dummy_input)
        self.assertEqual(logits.shape, (self.batch_size, 2))

        m_trans = RFTransformer(
            in_channels=self.in_channels,
            num_subcarriers=self.num_subcarriers,
            d_model=64,
            nhead=4,
            num_encoder_layers=2,
            num_classes=2,
        )
        logits, _ = m_trans(self.dummy_input)
        self.assertEqual(logits.shape, (self.batch_size, 2))


if __name__ == "__main__":
    unittest.main()
