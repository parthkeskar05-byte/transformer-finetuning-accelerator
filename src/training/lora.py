"""LoRA adapter configuration."""

from peft import LoraConfig, TaskType
from typing import Dict, Any, List


def create_lora_config(lora_params: Dict[str, Any]) -> LoraConfig:
    """Create LoRA configuration from params.

    Args:
        lora_params: Dictionary with rank, alpha, dropout, target_modules

    Returns:
        LoraConfig instance
    """
    return LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=lora_params.get('rank', 16),
        lora_alpha=lora_params.get('alpha', 32),
        lora_dropout=lora_params.get('dropout', 0.1),
        target_modules=lora_params.get('target_modules', ["query", "value"]),
        bias="none",
    )
