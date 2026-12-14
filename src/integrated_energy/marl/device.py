"""Device selection for MAPPO training while the physical environment stays on CPU."""

import torch


def resolve_training_device() -> torch.device:
    """Return CUDA when an NVIDIA CUDA runtime is available, otherwise CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
