"""
Unit tests for the CSI Preprocessor.
"""

import unittest
import numpy as np
from src.data.preprocessor import CSIPreprocessor


class TestCSIPreprocessor(unittest.TestCase):
    def setUp(self):
        self.preprocessor = CSIPreprocessor(
            hampel_window=5,
            hampel_n_sigmas=3.0,
            enable_phase_sanitization=True,
            enable_hampel=True,
            enable_normalization=True,
        )

    def test_hampel_filter_outlier_removal(self):
        arr = np.ones((50, 3, 1, 64))
        # Insert extreme impulse noise
        arr[25, 0, 0, 10] = 50.0
        filtered = self.preprocessor.apply_hampel_filter(arr)
        self.assertLess(filtered[25, 0, 0, 10], 10.0)

    def test_phase_sanitization_linear_detrend(self):
        # Create linear phase ramp
        T, N_r, N_t, N_s = 20, 3, 1, 64
        k = np.arange(N_s) - N_s / 2.0
        linear_phase = np.zeros((T, N_r, N_t, N_s))
        for t in range(T):
            for rx in range(N_r):
                linear_phase[t, rx, 0, :] = 0.15 * k + 1.2

        sanitized = self.preprocessor.sanitize_phase(linear_phase)
        # Residual linear trend should be close to zero
        residual_slope = np.polyfit(k, sanitized[0, 0, 0, :], 1)[0]
        self.assertAlmostEqual(residual_slope, 0.0, places=4)

    def test_full_preprocessing_shape(self):
        dummy_complex = np.random.randn(20, 3, 1, 256) + 1j * np.random.randn(20, 3, 1, 256)
        out = self.preprocessor.preprocess_tensor(dummy_complex)
        # Output shape should be (T, 2 * N_r * N_t * N_s) = (20, 2 * 3 * 1 * 256) = (20, 1536)
        self.assertEqual(out.shape, (20, 1536))
        self.assertEqual(out.dtype, np.float32)


if __name__ == "__main__":
    unittest.main()
