"""Test evaluation metrics."""

import numpy as np
from src.evaluation.evaluator import compute_metrics

def test_compute_metrics():
    preds = np.array([0, 1, 1, 0])
    labels = np.array([0, 1, 0, 0])
    metrics = compute_metrics(preds, labels)
    assert "accuracy" in metrics
    assert 0 <= metrics["accuracy"] <= 1
