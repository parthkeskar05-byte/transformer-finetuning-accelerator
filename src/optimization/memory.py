"""Memory optimization utilities."""

import torch
from typing import Optional


def enable_gradient_checkpointing(model) -> None:
    """Enable gradient checkpointing to reduce VRAM usage."""
    if hasattr(model, 'gradient_checkpointing_enable'):
        model.gradient_checkpointing_enable()


def get_memory_stats() -> dict:
    """Get current GPU memory statistics."""
    if torch.cuda.is_available():
        return {
            "allocated_gb": torch.cuda.memory_allocated() / 1e9,
            "reserved_gb": torch.cuda.memory_reserved() / 1e9,
            "max_allocated_gb": torch.cuda.max_memory_allocated() / 1e9,
        }
    return {"device": "cpu", "gpu_available": False}
