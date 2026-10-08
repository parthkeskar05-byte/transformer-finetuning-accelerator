"""Training entrypoint."""

import argparse
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.training.trainer import FineTuneTrainer


def main():
    parser = argparse.ArgumentParser(description="Fine-tune transformer with LoRA")
    parser.add_argument("--model", default="distilbert-base-uncased")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--lora_rank", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    args = parser.parse_args()
    print(f"Training config: {args}")


if __name__ == "__main__":
    main()
