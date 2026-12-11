"""
Training utilities: seed setting, A100 GPU configuration, AMP context, and checkpointing.
"""

from contextlib import nullcontext
import random
import numpy as np
import torch


def set_seed(seed: int = 42, deterministic: bool = False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        else:
            # Fast A100/Ampere TensorCore & cuDNN autotuning
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.deterministic = False
            torch.backends.cudnn.benchmark = True


def get_device(preferred: str = "auto") -> torch.device:
    if preferred in ("auto", "cuda") and torch.cuda.is_available():
        device = torch.device("cuda")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        return device
    return torch.device("cpu")


def get_amp_context(device: torch.device, enabled: bool = True):
    """
    Returns an autocast context manager optimized for NVIDIA A100 (bfloat16)
    with automatic fallback to float16 on pre-Ampere GPUs or nullcontext on CPU.
    """
    if not enabled or device.type != "cuda":
        return nullcontext(), None
    if torch.cuda.is_bf16_supported():
        # Native A100/H100 BF16: wide dynamic range, no GradScaler needed
        return torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16), None
    scaler = torch.amp.GradScaler("cuda")
    return torch.amp.autocast(device_type="cuda", dtype=torch.float16), scaler
