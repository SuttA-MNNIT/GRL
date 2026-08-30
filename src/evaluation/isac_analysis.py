"""
Joint ISAC Performance Analysis.
Models achievable communication rate (bps/Hz) under LOS/NLOS channel adaptation,
beamforming mismatch penalties, and detection latency effects.
"""

from typing import Dict, Any, List
import numpy as np


def simulate_isac_rate(
    time_steps_sec: np.ndarray,
    true_states: np.ndarray,      # 0=LOS, 1=NLOS
    predicted_probs: np.ndarray,  # Model predicted NLOS probability
    snr_los_db: float = 20.0,
    snr_nlos_db: float = 8.0,
    mismatch_penalty_db: float = 12.0,
    bandwidth_hz: float = 80e6,
) -> Dict[str, Any]:
    """
    Simulates instantaneous achievable rate (bps/Hz and Mbps) for:
    1. Oracle ISAC (Perfect instantaneous adaptation)
    2. Proposed Domain-Generalized ISAC (Fast ML adaptation)
    3. Unadapted Baseline ISAC (Assuming static LOS)
    """
    rates_oracle = []
    rates_proposed = []
    rates_unadapted = []

    snr_los_lin = 10.0 ** (snr_los_db / 10.0)
    snr_nlos_lin = 10.0 ** (snr_nlos_db / 10.0)
    snr_mismatched_lin = 10.0 ** ((snr_nlos_db - mismatch_penalty_db) / 10.0)

    for true_s, pred_p in zip(true_states, predicted_probs):
        # Oracle rate
        if true_s == 0:
            r_oracle = np.log2(1.0 + snr_los_lin)
        else:
            r_oracle = np.log2(1.0 + snr_nlos_lin)
        rates_oracle.append(r_oracle)

        # Proposed ML rate
        # If model correctly adapts to NLOS (pred_p > 0.5) when true_s == 1
        if true_s == 0:
            if pred_p <= 0.5:
                r_prop = np.log2(1.0 + snr_los_lin)
            else:
                # False alarm (unnecessary backoff)
                r_prop = np.log2(1.0 + 0.75 * snr_los_lin)
        else:
            if pred_p > 0.5:
                # Correct adaptation to multipath beamforming
                r_prop = np.log2(1.0 + snr_nlos_lin)
            else:
                # Missed detection (mismatched beamforming)
                r_prop = np.log2(1.0 + snr_mismatched_lin)
        rates_proposed.append(r_prop)

        # Unadapted baseline (always assumes LOS)
        if true_s == 0:
            r_unadapt = np.log2(1.0 + snr_los_lin)
        else:
            r_unadapt = np.log2(1.0 + snr_mismatched_lin)
        rates_unadapted.append(r_unadapt)

    rates_oracle = np.array(rates_oracle)
    rates_proposed = np.array(rates_proposed)
    rates_unadapted = np.array(rates_unadapted)

    throughput_oracle_mbps = rates_oracle * (bandwidth_hz / 1e6)
    throughput_proposed_mbps = rates_proposed * (bandwidth_hz / 1e6)
    throughput_unadapted_mbps = rates_unadapted * (bandwidth_hz / 1e6)

    return {
        "mean_rate_oracle_bps_hz": float(np.mean(rates_oracle)),
        "mean_rate_proposed_bps_hz": float(np.mean(rates_proposed)),
        "mean_rate_unadapted_bps_hz": float(np.mean(rates_unadapted)),
        "mean_throughput_proposed_mbps": float(np.mean(throughput_proposed_mbps)),
        "mean_throughput_unadapted_mbps": float(np.mean(throughput_unadapted_mbps)),
        "throughput_gain_percent": float(
            (np.mean(throughput_proposed_mbps) - np.mean(throughput_unadapted_mbps))
            / (np.mean(throughput_unadapted_mbps) + 1e-8)
            * 100.0
        ),
        "rates_oracle": rates_oracle.tolist(),
        "rates_proposed": rates_proposed.tolist(),
        "rates_unadapted": rates_unadapted.tolist(),
    }
