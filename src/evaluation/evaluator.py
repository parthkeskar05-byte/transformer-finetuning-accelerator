"""Model evaluation utilities."""

from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from typing import Dict, List
import numpy as np


def compute_metrics(predictions: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
    """Compute classification metrics.

    Args:
        predictions: Model predictions
        labels: Ground truth labels

    Returns:
        Dictionary of metric name to value
    """
    preds = np.argmax(predictions, axis=1) if predictions.ndim > 1 else predictions

    return {
        "accuracy": accuracy_score(labels, preds),
        "f1": f1_score(labels, preds, average="weighted"),
        "precision": precision_score(labels, preds, average="weighted"),
        "recall": recall_score(labels, preds, average="weighted"),
    }
