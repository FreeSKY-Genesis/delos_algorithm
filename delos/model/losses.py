"""Supervised contrastive loss.

Ported from the SupContrast reference implementation:

    Yonglong Tian, "Supervised Contrastive Learning" (2020)
    https://github.com/HobbitLong/SupContrast  (MIT license)

The only changes are that the device is inferred from the input tensors and a
zero-positive edge case is guarded.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class SupConLoss(nn.Module):
    """Supervised contrastive loss (also supports SimCLR when labels are None)."""

    def __init__(self, temperature: float = 0.07, contrast_mode: str = "all",
                 base_temperature: float = 0.07) -> None:
        super().__init__()
        if temperature <= 0 or base_temperature <= 0:
            raise ValueError("temperature and base_temperature must be positive")
        if contrast_mode not in ("all", "one"):
            raise ValueError("contrast_mode must be 'all' or 'one'")
        self.temperature = float(temperature)
        self.contrast_mode = str(contrast_mode)
        self.base_temperature = float(base_temperature)

    def forward(self, features, labels=None, mask=None):
        """Compute the loss.

        Args:
            features: hidden vectors of shape [batch, n_views, ...].
            labels: ground-truth labels of shape [batch].
            mask: contrastive mask of shape [batch, batch].
        """
        if features.ndim < 3:
            raise ValueError("features must be [batch, n_views, ...]")
        if features.ndim > 3:
            features = features.view(features.shape[0], features.shape[1], -1)
        device = features.device

        batch_size = features.shape[0]
        if labels is not None and mask is not None:
            raise ValueError("cannot define both labels and mask")
        if labels is None and mask is None:
            mask = torch.eye(batch_size, dtype=torch.float32, device=device)
        elif labels is not None:
            labels = labels.contiguous().view(-1, 1)
            if labels.shape[0] != batch_size:
                raise ValueError("number of labels does not match number of features")
            mask = torch.eq(labels, labels.T).float().to(device)
        else:
            mask = mask.float().to(device)

        contrast_count = features.shape[1]
        contrast_feature = torch.cat(torch.unbind(features, dim=1), dim=0)
        if self.contrast_mode == "one":
            anchor_feature = features[:, 0]
            anchor_count = 1
        elif self.contrast_mode == "all":
            anchor_feature = contrast_feature
            anchor_count = contrast_count
        else:
            raise ValueError("unknown contrast_mode: {}".format(self.contrast_mode))

        logits = torch.matmul(anchor_feature, contrast_feature.T) / self.temperature
        logits = logits - logits.max(dim=1, keepdim=True).values.detach()

        mask = mask.repeat(anchor_count, contrast_count)
        logits_mask = torch.scatter(
            torch.ones_like(mask), 1,
            torch.arange(batch_size * anchor_count, device=device).view(-1, 1), 0,
        )
        mask = mask * logits_mask

        # Normalise with log-sum-exp over the off-diagonal entries.  Explicit
        # exp() followed by log() underflows when the largest logit is the
        # masked self-similarity, which can happen for unnormalised features.
        masked_logits = logits.masked_fill(logits_mask == 0, float("-inf"))
        has_negative = logits_mask.sum(dim=1, keepdim=True) > 0
        masked_logits = masked_logits.masked_fill(~has_negative, 0.0)
        log_prob = logits - torch.logsumexp(masked_logits, dim=1, keepdim=True)

        positive_counts = mask.sum(dim=1)
        positive_counts = torch.where(positive_counts < 1e-6,
                                      torch.ones_like(positive_counts), positive_counts)
        mean_log_prob_pos = (mask * log_prob).sum(dim=1) / positive_counts

        loss = -(self.temperature / self.base_temperature) * mean_log_prob_pos
        return loss.view(anchor_count, batch_size).mean()


__all__ = ["SupConLoss"]
