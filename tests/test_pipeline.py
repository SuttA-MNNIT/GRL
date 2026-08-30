"""
Pipeline Integration Test.
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch

if hasattr(torch.backends, "mkldnn"):
    torch.backends.mkldnn.enabled = False

from src.data.csi_simulator import CSISimulator, DomainSpec
from src.data.preprocessor import CSIPreprocessor
from src.data.dataset import CSIDataset
from src.models import (
    SpatialOnlyCNN,
    StandardCNNLSTM,
    DG_CNNLSTM_DANN,
    RFTransformer,
    extract_handcrafted_features,
)
from src.training import (
    train_standard_model,
    train_proposed_dann,
    train_coral_model,
    train_mmd_model,
    evaluate_model,
)


class TestPipelineIntegration(unittest.TestCase):
    def test_full_pipeline_flow(self):
        dom = DomainSpec("Test", "Test", 8, 15.0, 10.0, -10.0)
        sim = CSISimulator(1, 3, 256)
        prep = CSIPreprocessor()

        X, y = sim.generate_domain_dataset(dom, 20, 20, window_size=50)
        X_p = prep.preprocess_dataset(X)
        self.assertEqual(X_p.shape, (40, 50, 1536))

        feats = extract_handcrafted_features(X_p)
        self.assertEqual(feats.shape, (40, 8))

        ds = CSIDataset(X_p, y)
        dl = torch.utils.data.DataLoader(ds, batch_size=16, shuffle=True)

        m_1d = SpatialOnlyCNN(6, 256)
        train_standard_model(m_1d, dl, num_epochs=1)

        m_lstm = StandardCNNLSTM(6, 256)
        train_standard_model(m_lstm, dl, num_epochs=1)

        m_dann = DG_CNNLSTM_DANN(6, 256, num_domains=2)
        train_proposed_dann(m_dann, dl, num_epochs=1)

        m_trans = RFTransformer(6, 256)
        train_standard_model(m_trans, dl, num_epochs=1)

        m_coral = StandardCNNLSTM(6, 256)
        train_coral_model(m_coral, dl, num_epochs=1)

        m_mmd = StandardCNNLSTM(6, 256)
        train_mmd_model(m_mmd, dl, num_epochs=1)

        y_t, y_p, y_pr, _ = evaluate_model(m_dann, dl)
        self.assertEqual(len(y_t), 40)
        print("\nAll model training and evaluation flows succeeded!")


if __name__ == "__main__":
    unittest.main()
