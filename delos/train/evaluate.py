"""Evaluation helpers for DELOS classifiers."""
from __future__ import annotations

import numpy as np
import torch


def _auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Area under the ROC curve via the rank statistic (no sklearn)."""
    labels = np.asarray(labels, dtype=bool)
    positives = labels.sum()
    negatives = labels.size - positives
    if positives == 0 or negatives == 0:
        return float("nan")
    order = np.argsort(scores)
    ranks = np.empty(scores.size, dtype=float)
    ranks[order] = np.arange(1, scores.size + 1)
    # average ranks for ties
    sorted_scores = scores[order]
    start = 0
    for index in range(1, sorted_scores.size + 1):
        if index == sorted_scores.size or sorted_scores[index] != sorted_scores[start]:
            if index - start > 1:
                ranks[order[start:index]] = ranks[order[start:index]].mean()
            start = index
    return float((ranks[labels].sum() - positives * (positives + 1) / 2.0) / (positives * negatives))


@torch.no_grad()
def predict_scores(model, classifier, loader, device="cpu"):
    """Return per-view scores, per-pair mean scores and pair labels."""
    model.eval()
    classifier.eval()
    view_scores, pair_scores, labels = [], [], []
    for images, batch_labels in loader:
        stacked = torch.cat(images, dim=0).to(device)
        features = model.encoder(stacked)
        scores = classifier(features).view(-1).cpu().numpy()
        n_views = len(images)
        scores = scores.reshape(n_views, -1)
        view_scores.append(scores)
        pair_scores.append(scores.mean(axis=0))
        labels.append(np.repeat(batch_labels.numpy(), 1))
    if not pair_scores:
        return np.empty(0), np.empty(0), np.empty(0)
    return (np.concatenate(view_scores, axis=1),
            np.concatenate(pair_scores),
            np.concatenate(labels))


def classification_metrics(scores: np.ndarray, labels: np.ndarray, threshold: float = 0.5):
    """Accuracy, ROC AUC and false-positive rate at a fixed threshold."""
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=float)
    predictions = (scores >= threshold).astype(float)
    accuracy = float((predictions == labels).mean()) if labels.size else float("nan")
    positives = labels == 1
    negatives = labels == 0
    fpr = float(predictions[negatives].mean()) if negatives.any() else float("nan")
    tpr = float(predictions[positives].mean()) if positives.any() else float("nan")
    return {
        "accuracy": accuracy,
        "auc": _auc(scores, labels),
        "fpr": fpr,
        "tpr": tpr,
        "n": int(labels.size),
    }


__all__ = ["classification_metrics", "predict_scores"]
