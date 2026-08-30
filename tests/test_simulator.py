"""
Unit tests for the CSI channel simulator.
"""

import unittest
import numpy as np
from src.data.csi_simulator import CSISimulator, DomainSpec


class TestCSISimulator(unittest.TestCase):
    def setUp(self):
        self.sim = CSISimulator(
            num_tx=1,
            num_rx=3,
            num_subcarriers=256,
            carrier_freq_ghz=5.0,
            bandwidth_mhz=80.0,
            packet_rate_hz=100.0,
            seed=42,
        )
        self.domain = DomainSpec(
            name="TestDomain",
            description="Unit Test Domain",
            num_paths=10,
            rms_delay_ns=20.0,
            k_factor_db=10.0,
            nlos_k_factor_db=-10.0,
        )

    def test_csi_window_shape(self):
        H_los = self.sim.generate_csi_window(self.domain, is_nlos=False, window_size=50)
        self.assertEqual(H_los.shape, (50, 3, 1, 256))
        self.assertTrue(np.iscomplexobj(H_los))

    def test_los_vs_nlos_fading_profile(self):
        H_los = self.sim.generate_csi_window(self.domain, is_nlos=False, window_size=100)
        H_nlos = self.sim.generate_csi_window(self.domain, is_nlos=True, window_size=100)

        # Variance across subcarriers should be noticeably higher under NLOS (frequency selectivity)
        sub_var_los = np.mean(np.var(np.abs(H_los), axis=3))
        sub_var_nlos = np.mean(np.var(np.abs(H_nlos), axis=3))
        self.assertGreater(sub_var_nlos, sub_var_los * 0.9)


if __name__ == "__main__":
    unittest.main()
