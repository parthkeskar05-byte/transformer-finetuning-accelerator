"""Model quantization utilities."""

from transformers import BitsAndBytesConfig
import torch
from typing import Optional


def get_quantization_config(mode: Optional[str] = None) -> Optional[BitsAndBytesConfig]:
    """Get quantization config for model loading.

    Args:
        mode: "4bit", "8bit", or None for no quantization

    Returns:
        BitsAndBytesConfig or None
    """
    if mode == "4bit":
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
    elif mode == "8bit":
        return BitsAndBytesConfig(load_in_8bit=True)
    return None
