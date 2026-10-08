"""Training loop with LoRA and mixed-precision support."""

import torch
from transformers import AutoModelForSequenceClassification, TrainingArguments, Trainer
from peft import get_peft_model, TaskType
from typing import Dict, Any, Optional
import yaml

from .lora import create_lora_config
from ..utils.logger import setup_logger

logger = setup_logger(__name__)


class FineTuneTrainer:
    """Trainer for fine-tuning transformers with LoRA."""

    def __init__(self, config_path: str = "config/config.yaml"):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)

        self.model = None
        self.training_args = None

    def load_model(self, num_labels: int = 2) -> None:
        """Load base model and apply LoRA adapters."""
        model_name = self.config['model']['name']
        logger.info(f"Loading model: {model_name}")

        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name, num_labels=num_labels
        )

        # Apply LoRA
        lora_config = create_lora_config(self.config['lora'])
        self.model = get_peft_model(self.model, lora_config)

        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.model.parameters())
        logger.info(f"Trainable params: {trainable:,} / {total:,} ({100*trainable/total:.2f}%)")

    def get_training_args(self) -> TrainingArguments:
        """Build training arguments from config."""
        tc = self.config['training']
        return TrainingArguments(
            output_dir=tc['output_dir'],
            num_train_epochs=tc['epochs'],
            per_device_train_batch_size=tc['batch_size'],
            learning_rate=tc['learning_rate'],
            weight_decay=tc['weight_decay'],
            warmup_steps=tc['warmup_steps'],
            fp16=tc['fp16'],
            gradient_checkpointing=tc['gradient_checkpointing'],
            logging_steps=10,
            save_strategy="epoch",
            evaluation_strategy="epoch",
            load_best_model_at_end=True,
        )

    def train(self, train_dataset, eval_dataset=None) -> Dict[str, float]:
        """Run training loop."""
        if self.model is None:
            raise RuntimeError("Call load_model() before training")

        training_args = self.get_training_args()
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
        )

        result = trainer.train()
        logger.info(f"Training complete. Loss: {result.training_loss:.4f}")
        return {"loss": result.training_loss}
