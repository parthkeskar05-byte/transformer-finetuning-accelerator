"""Evaluation entrypoint."""

import argparse

def main():
    parser = argparse.ArgumentParser(description="Evaluate fine-tuned model")
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset", required=True)
    args = parser.parse_args()
    print(f"Evaluating: {args.model} on {args.dataset}")


if __name__ == "__main__":
    main()
