"""
Latency, Throughput, FLOPs, and Computational Profiler for Edge/ISAC Feasibility.
"""

import time
from typing import Dict, Any, Tuple
import numpy as np
import torch
import torch.nn as nn


def count_parameters(model: nn.Module) -> Tuple[int, int, float]:
    """
    Returns:
        total_params: int
        trainable_params: int
        memory_mb: float (rough estimate of parameter size)
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    param_size_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    buffer_size_bytes = sum(b.numel() * b.element_size() for b in model.buffers())
    memory_mb = (param_size_bytes + buffer_size_bytes) / (1024.0 * 1024.0)
    return total_params, trainable_params, memory_mb


def estimate_flops(model: nn.Module, input_shape: Tuple[int, ...]) -> int:
    """
    Estimates FLOPs for a forward pass.
    """
    total_flops = 0
    # Approximate FLOPs for 1D convolutions and Linear layers
    for m in model.modules():
        if isinstance(m, nn.Conv1d):
            # 2 * cin * cout * kernel * out_len
            cin = m.in_channels
            cout = m.out_channels
            k = m.kernel_size[0]
            # Assumed input length
            out_len = 128
            flops = 2 * cin * cout * k * out_len
            total_flops += flops * input_shape[1]  # across T slices
        elif isinstance(m, nn.Linear):
            flops = 2 * m.in_features * m.out_features
            total_flops += flops
        elif isinstance(m, nn.LSTM):
            # 4 * (in_dim * hidden_dim + hidden_dim^2) * 2 per step
            flops = 4 * (m.input_size * m.hidden_size + m.hidden_size ** 2) * 2 * input_shape[1]
            total_flops += flops
    return total_flops


def profile_inference_latency(
    model: nn.Module,
    input_shape: Tuple[int, ...] = (1, 100, 1536),
    num_warmup: int = 25,
    num_runs: int = 150,
    device: torch.device = torch.device("cpu"),
) -> Dict[str, Any]:
    """
    Profiles detailed latency statistics on target hardware.
    """
    model.eval()
    model.to(device)

    dummy_input = torch.randn(*input_shape, device=device)

    # Warmup
    with torch.no_grad():
        for _ in range(num_warmup):
            _ = model(dummy_input)

    # Measurement
    latencies_ms = []
    with torch.no_grad():
        for _ in range(num_runs):
            t_start = time.perf_counter()
            _ = model(dummy_input)
            t_end = time.perf_counter()
            latencies_ms.append((t_end - t_start) * 1000.0)

    latencies_ms = np.array(latencies_ms)
    total_params, trainable_params, memory_mb = count_parameters(model)
    flops = estimate_flops(model, input_shape)

    return {
        "mean_latency_ms": float(np.mean(latencies_ms)),
        "std_latency_ms": float(np.std(latencies_ms)),
        "median_latency_ms": float(np.median(latencies_ms)),
        "p95_latency_ms": float(np.percentile(latencies_ms, 95)),
        "p99_latency_ms": float(np.percentile(latencies_ms, 99)),
        "min_latency_ms": float(np.min(latencies_ms)),
        "max_latency_ms": float(np.max(latencies_ms)),
        "throughput_fps": float(1000.0 / np.mean(latencies_ms)),
        "total_parameters": total_params,
        "total_params": total_params,
        "trainable_parameters": trainable_params,
        "trainable_params": trainable_params,
        "memory_footprint_mb": memory_mb,
        "estimated_flops": flops,
    }
