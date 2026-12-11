"""
High-Performance Vectorized CSI Data Preprocessor (Leakage-Free).
Implements:
1. Temporal Hampel Filtering (Vectorized MAD-based impulse noise removal)
2. CFO/SFO Phase Sanitization (Vectorized unwrapping & centered linear detrending across subcarriers)
3. Strict Source-Only Subcarrier Z-Score Standardization (fit on source train split only)
"""

from typing import Optional, Tuple
import numpy as np
from scipy.ndimage import median_filter


class CSIPreprocessor:
    """
    Applies stateless per-window CSI preprocessing and stateful source-only Z-score
    standardization to prevent target-domain statistical leakage.
    """

    def __init__(
        self,
        hampel_window: int = 5,
        hampel_n_sigmas: float = 3.0,
        enable_phase_sanitization: bool = True,
        enable_hampel: bool = True,
        enable_normalization: bool = False,
    ):
        self.hampel_window = hampel_window
        self.hampel_n_sigmas = hampel_n_sigmas
        self.enable_phase_sanitization = enable_phase_sanitization
        self.enable_hampel = enable_hampel
        # Default False for per-window normalization; use fit_source_scaler / transform_source_scaler
        # on source-training data only to guarantee zero target leakage.
        self.enable_normalization = enable_normalization
        self.scaler_mean_: Optional[np.ndarray] = None
        self.scaler_std_: Optional[np.ndarray] = None

    def apply_hampel_filter(self, amplitude: np.ndarray) -> np.ndarray:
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
        unwrapped = np.unwrap(phase, axis=-1)
        if not self.enable_phase_sanitization:
            return unwrapped

        N_s = phase.shape[-1]
        k_indices = np.arange(1, N_s + 1, dtype=np.float32)
        k_bar = (N_s + 1.0) / 2.0
        k_centered = k_indices - k_bar

        k_shape = [1] * (phase.ndim - 1) + [N_s]
        k_centered_bc = k_centered.reshape(k_shape)

        # Centered linear phase detrending across subcarriers
        slope = (unwrapped[..., -1:] - unwrapped[..., :1]) / max(N_s - 1, 1)
        p_mean = np.mean(unwrapped, axis=-1, keepdims=True)
        detrended = unwrapped - slope * k_centered_bc - p_mean
        return detrended.astype(np.float32)

    def preprocess_tensor(self, H_complex: np.ndarray) -> np.ndarray:
        """
        Stateless per-window CSI preprocessing:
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
        Preprocesses an entire dataset of complex CSI windows.
        Input: (N, T, N_r, N_t, N_s) complex
        Output: (N, T, 2 * N_r * N_t * N_s) float32
        """
        N, T, N_r, N_t, N_s = X_complex.shape
        out_dim = 2 * N_r * N_t * N_s
        out = np.empty((N, T, out_dim), dtype=np.float32)
        for i in range(N):
            out[i] = self.preprocess_tensor(X_complex[i])
        return out

    def fit_source_scaler(self, X_source_train: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Fits subcarrier-wise Z-score normalization statistics EXCLUSIVELY on source
        training windows of shape (N_src_train, T, D). Guarantees zero target leakage.
        """
        # Compute mean and std over (N, T) for each feature dimension D
        self.scaler_mean_ = np.mean(X_source_train, axis=(0, 1), keepdims=True).astype(np.float32)
        self.scaler_std_ = (np.std(X_source_train, axis=(0, 1), keepdims=True) + 1e-8).astype(np.float32)
        return self.scaler_mean_, self.scaler_std_

    def transform_source_scaler(self, X: np.ndarray) -> np.ndarray:
        """
        Applies source-fitted Z-score statistics to source train, source val, or target test.
        """
        if self.scaler_mean_ is None or self.scaler_std_ is None:
            raise RuntimeError("Source scaler must be fitted on source training data before transform.")
        return ((X - self.scaler_mean_) / self.scaler_std_).astype(np.float32)
