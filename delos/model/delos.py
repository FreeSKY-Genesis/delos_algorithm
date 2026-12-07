"""DELOS network definitions.

This is the DELOS reference network:

* encoder: five 1D convolution blocks (1 -> 16 -> 32 -> 64 -> 128 -> 256
  channels), each block containing two Conv1d(kernel=5, padding=2) layers,
  a MaxPool1d(5, stride=2), batch normalization and dropout; the
  flattened feature map is adaptively pooled to 2048 values;
* contrastive projection head: 2048 -> 2048 -> 128 with an L2-normalized
  output (used only during training);
* classifier: three fully connected layers (2048 -> 512 -> 512 -> 1 with
  batch normalization, dropout and a sigmoid transit score).  The manuscript
  writes the equivalent two-class softmax form (2048 -> 512 -> 512 -> 2); this
  implementation uses the equivalent single-logit sigmoid parameterization.

Input contract: float32 arrays of shape [batch, 1, 4096] holding phase-folded,
binned and per-curve z-score-normalized light curves.
"""
from __future__ import annotations

import torch.nn as nn
from torch import Tensor
from torch.nn import functional as F


class DELOSEncoder(nn.Module):
    """1D CNN encoder producing a 2048-dimensional light-curve feature."""

    def __init__(self, input_bins: int = 4096, feature_dim: int = 2048) -> None:
        super().__init__()
        if feature_dim != 2048:
            raise ValueError("the trained DELOS encoder uses feature_dim=2048")
        self.input_bins = int(input_bins)
        self.feature_dim = int(feature_dim)
        self.fc_global = nn.Sequential(
            nn.Conv1d(1, 16, 5, stride=1, padding=2),
            nn.ReLU(),
            nn.Conv1d(16, 16, 5, stride=1, padding=2),
            nn.ReLU(),
            nn.MaxPool1d(5, stride=2),
            nn.BatchNorm1d(16),
            nn.Dropout(0.3),
            nn.Conv1d(16, 32, 5, stride=1, padding=2),
            nn.ReLU(),
            nn.Conv1d(32, 32, 5, stride=1, padding=2),
            nn.ReLU(),
            nn.MaxPool1d(5, stride=2),
            nn.BatchNorm1d(32),
            nn.Dropout(0.3),
            nn.Conv1d(32, 64, 5, stride=1, padding=2),
            nn.ReLU(),
            nn.Conv1d(64, 64, 5, stride=1, padding=2),
            nn.ReLU(),
            nn.MaxPool1d(5, stride=2),
            nn.BatchNorm1d(64),
            nn.Dropout(0.3),
            nn.Conv1d(64, 128, 5, stride=1, padding=2),
            nn.ReLU(),
            nn.Conv1d(128, 128, 5, stride=1, padding=2),
            nn.ReLU(),
            nn.MaxPool1d(5, stride=2),
            nn.BatchNorm1d(128),
            nn.Dropout(0.3),
            nn.Conv1d(128, 256, 5, stride=1, padding=2),
            nn.ReLU(),
            nn.Conv1d(256, 256, 5, stride=1, padding=2),
            nn.ReLU(),
            nn.MaxPool1d(5, stride=2),
            nn.BatchNorm1d(256),
            nn.Dropout(0.3),
        )
        self.avgpool = nn.AdaptiveAvgPool1d((self.feature_dim,))

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim == 2:
            x = x.unsqueeze(1)
        elif x.ndim == 3:
            x = x.view(x.shape[0], 1, -1)
        if x.ndim != 3 or x.shape[1] != 1:
            raise ValueError("expected input of shape [batch, 1, input_bins]")
        if x.shape[-1] != self.input_bins:
            raise ValueError(
                "expected {} phase bins per light curve, got {}".format(
                    self.input_bins, x.shape[-1]
                )
            )
        features = self.fc_global(x)
        features = features.reshape(features.shape[0], -1)
        return self.avgpool(features.unsqueeze(1)).squeeze(1)


class DELOSClassifier(nn.Module):
    """Binary transit-likeness classifier on encoder features."""

    def __init__(self, feature_dim: int = 2048) -> None:
        super().__init__()
        if feature_dim != 2048:
            raise ValueError("the trained DELOS classifier uses feature_dim=2048")
        self.fc1 = nn.Linear(feature_dim, 512)
        self.fc2 = nn.Linear(512, 512)
        self.drop = nn.Dropout(0.3)
        self.fc3 = nn.Linear(512, 1)
        self.bch = nn.BatchNorm1d(512)
        self.sigmoid = nn.Sigmoid()

    def forward_logits(self, features: Tensor) -> Tensor:
        x = F.relu(self.fc1(features))
        x = F.relu(self.fc2(x))
        x = self.bch(x)
        x = self.drop(x)
        return self.fc3(x)

    def forward(self, features: Tensor) -> Tensor:
        return self.sigmoid(self.forward_logits(features))


class DELOSContrastiveModel(nn.Module):
    """Encoder plus the supervised-contrastive projection head (training only)."""

    def __init__(self, head: str = "mlp", feat_dim: int = 128,
                 input_bins: int = 4096, feature_dim: int = 2048) -> None:
        super().__init__()
        self.encoder = DELOSEncoder(input_bins=input_bins, feature_dim=feature_dim)
        if head == "linear":
            self.head = nn.Linear(feature_dim, feat_dim)
        elif head == "mlp":
            self.head = nn.Sequential(
                nn.Linear(feature_dim, feature_dim),
                nn.ReLU(inplace=True),
                nn.Linear(feature_dim, feat_dim),
            )
        else:
            raise ValueError("unsupported projection head: {!r}".format(head))

    def forward(self, light_curves: Tensor):
        features = self.encoder(light_curves)
        return F.normalize(self.head(features), dim=1), features


class DELOS(nn.Module):
    """Encoder plus transit classifier: the inference model."""

    def __init__(self, input_bins: int = 4096, feature_dim: int = 2048) -> None:
        super().__init__()
        self.encoder = DELOSEncoder(input_bins=input_bins, feature_dim=feature_dim)
        self.classifier = DELOSClassifier(feature_dim=feature_dim)

    def extract_features(self, light_curves: Tensor) -> Tensor:
        return self.encoder(light_curves)

    def forward_logits(self, light_curves: Tensor) -> Tensor:
        return self.classifier.forward_logits(self.extract_features(light_curves))

    def forward(self, light_curves: Tensor) -> Tensor:
        return self.classifier(self.extract_features(light_curves))


# Legacy names used by the original training script and checkpoints.
FeatureExtractor = DELOSEncoder
LinearClassifier = DELOSClassifier
SupConResNet = DELOSContrastiveModel

__all__ = [
    "DELOS",
    "DELOSClassifier",
    "DELOSContrastiveModel",
    "DELOSEncoder",
    "FeatureExtractor",
    "LinearClassifier",
    "SupConResNet",
]
