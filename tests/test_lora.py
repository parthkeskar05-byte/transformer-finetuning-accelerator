"""Test LoRA configuration."""

from src.training.lora import create_lora_config

def test_create_lora_config():
    params = {"rank": 8, "alpha": 16, "dropout": 0.1}
    config = create_lora_config(params)
    assert config.r == 8
    assert config.lora_alpha == 16
