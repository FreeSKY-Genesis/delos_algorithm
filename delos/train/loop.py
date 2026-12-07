"""Two-stage supervised-contrastive training of DELOS.

Each batch contains batch_size pairs; every pair contributes n_views light
curves.  The encoder and projection head are optimized with the supervised
contrastive loss over the n_views representations, while the classifier is
trained with binary cross-entropy on the raw encoder features.  This mirrors
the training procedure described in paper Sect. 2.2.5 and 2.3.2.
"""
from __future__ import annotations

import csv
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from ..model import (
    DELOSClassifier,
    DELOSContrastiveModel,
    SupConLoss,
    save_checkpoint,
)
from ..utils import resolve_device, set_seed, write_json
from .config import TrainConfig
from .dataset import make_loader
from .evaluate import classification_metrics, predict_scores


def _device(cfg: TrainConfig) -> str:
    return resolve_device(cfg.device)


def _warmup_lr(base_lr: float, epoch: int, warmup_epochs: int) -> float:
    if warmup_epochs <= 0:
        return base_lr
    return base_lr * min(1.0, (epoch + 1) / float(warmup_epochs))


def _contrastive_features(model, images, device):
    stacked = torch.cat(images, dim=0).to(device)
    features, _ = model(stacked)
    batch_size = images[0].shape[0]
    chunks = torch.split(features, batch_size, dim=0)
    return torch.cat([chunk.unsqueeze(1) for chunk in chunks], dim=1), batch_size


def train_one_epoch(model, classifier, losses, optimizers, loader, cfg, device, epoch, log):
    model.train()
    classifier.train()
    optimizer_contrastive, optimizer_classifier = optimizers
    criterion, criterion_classifier = losses
    total_loss, total_classifier_loss, batches = 0.0, 0.0, 0

    for step, (images, labels) in enumerate(loader):
        labels = labels.to(device)
        batch_size = labels.shape[0]

        features, _ = _contrastive_features(model, images, device)
        loss = criterion(features, labels)
        optimizer_contrastive.zero_grad()
        loss.backward()
        optimizer_contrastive.step()

        model.eval()
        with torch.no_grad():
            stacked = torch.cat(images, dim=0).to(device)
            _, class_features = model(stacked)
        chunks = torch.split(class_features, batch_size, dim=0)
        loss_classifier = sum(
            criterion_classifier(classifier(chunk).view(-1), labels)
            for chunk in chunks
        ) / len(chunks)
        classifier.train()
        optimizer_classifier.zero_grad()
        loss_classifier.backward()
        optimizer_classifier.step()
        model.train()

        total_loss += float(loss.item())
        total_classifier_loss += float(loss_classifier.item())
        batches += 1
        if cfg.log_every and step % cfg.log_every == 0:
            log("  epoch {} step {}: contrastive {:.4f} classifier {:.4f}".format(
                epoch + 1, step, loss.item(), loss_classifier.item()))

    return {
        "contrastive_loss": total_loss / max(batches, 1),
        "classifier_loss": total_classifier_loss / max(batches, 1),
    }


@torch.no_grad()
def validate(model, classifier, loader, device):
    view_scores, pair_scores, labels = predict_scores(model, classifier, loader, device)
    view_metrics = classification_metrics(view_scores.ravel(), np.repeat(labels, view_scores.shape[0]))
    pair_metrics = classification_metrics(pair_scores, labels)
    return {"view": view_metrics, "pair": pair_metrics}


def train(cfg: TrainConfig, log=print) -> dict:
    """Train DELOS and return a summary of the run."""
    cfg.validate()
    device = _device(cfg)
    set_seed(cfg.seed)
    if str(cfg.device).startswith("cuda") and device == "cpu":
        log("CUDA requested but not available; training on CPU")
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_loader = make_loader(cfg.train_dir, batch_size=cfg.batch_size,
                               n_views=cfg.n_views, shuffle=True,
                               num_workers=cfg.num_workers)
    valid_loader = make_loader(cfg.valid_dir, batch_size=cfg.batch_size,
                               n_views=cfg.n_views, shuffle=False,
                               num_workers=cfg.num_workers)

    model = DELOSContrastiveModel(feat_dim=cfg.projection_dim,
                                  input_bins=cfg.input_bins,
                                  feature_dim=cfg.feature_dim).to(device)
    classifier = DELOSClassifier(feature_dim=cfg.feature_dim).to(device)
    criterion = SupConLoss(temperature=cfg.temperature,
                           base_temperature=cfg.base_temperature)
    criterion_classifier = nn.BCELoss()

    optimizer_contrastive = torch.optim.Adam(
        model.parameters(), lr=cfg.lr_contrastive, betas=(0.9, 0.999),
        eps=1e-08, weight_decay=cfg.weight_decay,
    )
    optimizer_classifier = torch.optim.Adam(
        classifier.parameters(), lr=cfg.lr_classifier, betas=(0.9, 0.999),
        eps=1e-08, weight_decay=cfg.weight_decay,
    )

    history = []
    best_accuracy, best_epoch, epochs_without_improvement = -1.0, -1, 0
    started = time.time()

    for epoch in range(cfg.epochs):
        for base_lr, optimizer in (
            (cfg.lr_contrastive, optimizer_contrastive),
            (cfg.lr_classifier, optimizer_classifier),
        ):
            lr = _warmup_lr(base_lr, epoch, cfg.warmup_epochs)
            for group in optimizer.param_groups:
                group["lr"] = lr

        losses = train_one_epoch(model, classifier, (criterion, criterion_classifier),
                                 (optimizer_contrastive, optimizer_classifier),
                                 train_loader, cfg, device, epoch, log)
        metrics = validate(model, classifier, valid_loader, device)
        record = {
            "epoch": epoch + 1,
            "contrastive_loss": losses["contrastive_loss"],
            "classifier_loss": losses["classifier_loss"],
            "val_view_accuracy": metrics["view"]["accuracy"],
            "val_pair_accuracy": metrics["pair"]["accuracy"],
            "val_auc": metrics["pair"]["auc"],
        }
        history.append(record)
        log(
            "epoch {}/{}: contrastive {:.4f}, classifier {:.4f}, "
            "val view acc {:.4f}, pair acc {:.4f}, auc {:.4f}".format(
                epoch + 1, cfg.epochs, record["contrastive_loss"],
                record["classifier_loss"], record["val_view_accuracy"],
                record["val_pair_accuracy"], record["val_auc"],
            )
        )

        if record["val_view_accuracy"] > best_accuracy:
            best_accuracy = record["val_view_accuracy"]
            best_epoch = epoch + 1
            epochs_without_improvement = 0
            checkpoint = output_dir / cfg.checkpoint_name
            save_checkpoint(
                checkpoint, model.encoder, classifier,
                metadata={
                    "architecture": "delos-v1",
                    "epoch": epoch + 1,
                    "val_view_accuracy": record["val_view_accuracy"],
                    "val_pair_accuracy": record["val_pair_accuracy"],
                    "config": cfg.__dict__,
                },
            )
            log("  saved checkpoint {} (accuracy {:.4f})".format(checkpoint, best_accuracy))
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= cfg.early_stopping_patience:
                log("early stopping at epoch {}".format(epoch + 1))
                break

    elapsed = time.time() - started
    _write_history(output_dir / "history.csv", history)
    summary = {
        "best_val_view_accuracy": best_accuracy,
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "seconds": round(elapsed, 2),
        "device": device,
        "config": cfg.__dict__,
    }
    write_json(output_dir / "summary.json", summary)
    return summary


def _write_history(path: Path, history):
    if not history:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)


__all__ = ["train", "train_one_epoch", "validate"]
