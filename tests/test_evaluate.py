"""Tests of the evaluation helpers."""
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from delos.model import DELOS
from delos.train.dataset import collate_pairs
from delos.train.evaluate import classification_metrics, predict_scores


class _RandomPairs(Dataset):
    def __init__(self, n_pairs=4, n_views=3, n_bins=4096):
        self.n_pairs = n_pairs
        self.n_views = n_views
        self.n_bins = n_bins

    def __len__(self):
        return self.n_pairs

    def __getitem__(self, index):
        generator = torch.Generator().manual_seed(index)
        views = [torch.randn(1, self.n_bins, generator=generator)
                 for _ in range(self.n_views)]
        return views, torch.tensor([float(index % 2)])


def _loader():
    return DataLoader(_RandomPairs(), batch_size=2, collate_fn=collate_pairs,
                      shuffle=False)


def test_metrics_perfect_separation():
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    labels = np.array([0, 0, 1, 1])
    metrics = classification_metrics(scores, labels, threshold=0.5)
    assert metrics["accuracy"] == 1.0
    assert metrics["auc"] == 1.0
    assert metrics["fpr"] == 0.0
    assert metrics["tpr"] == 1.0
    assert metrics["n"] == 4


def test_metrics_inverted_scores():
    scores = np.array([0.9, 0.8, 0.2, 0.1])
    labels = np.array([0, 0, 1, 1])
    metrics = classification_metrics(scores, labels, threshold=0.5)
    assert metrics["accuracy"] == 0.0
    assert metrics["auc"] == 0.0


def test_predict_scores_shapes_and_range():
    model = DELOS().eval()
    view_scores, pair_scores, labels = predict_scores(model, model.classifier,
                                                      _loader(), device="cpu")
    assert view_scores.shape == (3, 4)
    assert pair_scores.shape == (4,)
    assert labels.shape == (4,)
    assert np.all((view_scores >= 0) & (view_scores <= 1))
    assert np.allclose(pair_scores, view_scores.mean(axis=0))
