"""
High-Performance Vectorized CSI Data Preprocessor.
Implements:
1. Temporal Hampel Filtering (Vectorized MAD-based impulse noise removal)
2. CFO/SFO Phase Sanitization (Vectorized unwrapping & linear slope detrending across subcarriers)
3. Subcarrier Concatenation & Z-Score Normalization
"""

import numpy as np
from scipy.ndimage import median_filter


class CSIPreprocessor:
    """
    Applies the full CSI preprocessing pipeline matching Section IV-A of the paper.
    Fully vectorized across batch, temporal, spatial, and subcarrier dimensions.
    """

    def __init__(
        self,
        hampel_window: int = 5,
        hampel_n_sigmas: float = 3.0,
        enable_phase_sanitization: bool = True,
        enable_hampel: bool = True,
        enable_normalization: bool = True,
    ):
        self.hampel_window = hampel_window
        self.hampel_n_sigmas = hampel_n_sigmas
        self.enable_phase_sanitization = enable_phase_sanitization
        self.enable_hampel = enable_hampel
        self.enable_normalization = enable_normalization

    def apply_hampel_filter(self, amplitude: np.ndarray) -> np.ndarray:
        """
        Vectorized Hampel filter along the temporal axis.
        Works for 4D (T, N_r, N_t, N_s) or 5D (N, T, N_r, N_t, N_s).
        """
        W = self.hampel_window
        if amplitude.ndim == 4:
            size = (W, 1, 1, 1)
        elif amplitude.ndim == 5:
            size = (1, W, 1, 1, 1)
        else:
            size = (W,) + (1,) * (amplitude.ndim - 1)

        x_med = median_filter(amplitude, size=size, mode="reflect")
        diff = np.abs(amplitude - x_med)
        mad = median_filter(diff, size=size, mode="reflect")
        sigma = 1.4826 * mad
        threshold = self.hampel_n_sigmas * sigma
        outliers = diff > threshold
        filtered = amplitude.copy()
        filtered[outliers] = x_med[outliers]
        return filtered

    def sanitize_phase(self, phase: np.ndarray) -> np.ndarray:
        """
        Vectorized phase unwrapping and CFO/SFO linear detrending across subcarrier axis (-1).
        Works for 4D (T, N_r, N_t, N_s) or 5D (N, T, N_r, N_t, N_s).
        """
        unwrapped = np.unwrap(phase, axis=-1)
        if not self.enable_phase_sanitization:
            return unwrapped

        N_s = phase.shape[-1]
        k_indices = np.arange(N_s) - N_s / 2.0  # (N_s,)
        k_mean = np.mean(k_indices)
        k_diff = k_indices - k_mean
        k_var = np.sum(k_diff ** 2) + 1e-12

        # Reshape k_diff for broadcasting
        k_shape = [1] * (phase.ndim - 1) + [N_s]
        k_indices_bc = k_indices.reshape(k_shape)
        k_diff_bc = k_diff.reshape(k_shape)

        p_mean = np.mean(unwrapped, axis=-1, keepdims=True)
        p_diff = unwrapped - p_mean

        slope = np.sum(p_diff * k_diff_bc, axis=-1, keepdims=True) / k_var
        intercept = p_mean - slope * k_mean

        fitted_line = slope * k_indices_bc + intercept
        detrended = unwrapped - fitted_line
        return detrended

    def preprocess_tensor(self, H_complex: np.ndarray) -> np.ndarray:
        """
        Preprocesses a single complex CSI tensor:
        Input: (T, N_r, N_t, N_s) complex
        Output: (T, 2 * N_r * N_t * N_s) float32
        """
        amplitude = np.abs(H_complex).astype(np.float32)
        raw_phase = np.angle(H_complex).astype(np.float32)

        if self.enable_hampel:
            amplitude = self.apply_hampel_filter(amplitude)

        phase = self.sanitize_phase(raw_phase)

        T, N_r, N_t, N_s = amplitude.shape
        amp_reshaped = amplitude.reshape(T, N_r * N_t, N_s)
        phase_reshaped = phase.reshape(T, N_r * N_t, N_s)

        combined = np.concatenate([amp_reshaped, phase_reshaped], axis=1)
        flat_features = combined.reshape(T, -1)

        if self.enable_normalization:
            mean = np.mean(flat_features, axis=0, keepdims=True)
            std = np.std(flat_features, axis=0, keepdims=True) + 1e-8
            flat_features = (flat_features - mean) / std

        return flat_features.astype(np.float32)

    def preprocess_dataset(self, X_complex: np.ndarray) -> np.ndarray:
        """
        Memory-safe preprocessing for an entire dataset of complex CSI matrices.
        Input: (N, T, N_r, N_t, N_s) complex
        Output: (N, T, 2 * N_r * N_t * N_s) float32
        """
        N, T, N_r, N_t, N_s = X_complex.shape
        out_dim = 2 * N_r * N_t * N_s
        out = np.empty((N, T, out_dim), dtype=np.float32)
        for i in range(N):
            out[i] = self.preprocess_tensor(X_complex[i])
        return out
