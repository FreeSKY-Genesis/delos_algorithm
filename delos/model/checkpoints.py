"""Checkpoint I/O for DELOS.

Two formats are supported:

* the release bundle (preferred): one .pt file containing the encoder and
  classifier state_dict objects plus metadata;
* the legacy full-object pickle produced by the original training script
  (torch.save(model)), loaded with class shims for migration only.

Legacy pickles execute arbitrary Python code when unpickled; only load files
whose origin you trust.
"""
from __future__ import annotations

import contextlib
import threading
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

import torch

import __main__

from .delos import (
    DELOS,
    DELOSClassifier,
    DELOSEncoder,
    FeatureExtractor,
    LinearClassifier,
    SupConResNet,
)

CHECKPOINT_FORMAT_VERSION = 1
ARCHITECTURE_NAME = "delos-v1"
ENCODER_PREFIX = "encoder."
UNUSED_ENCODER_PREFIXES = ("bn_16.", "bn_64.", "bn_256.", "bn_512.")

_LEGACY_LOCK = threading.RLock()


@contextlib.contextmanager
def _legacy_class_shims():
    """Expose legacy class names in __main__ while unpickling."""
    with _LEGACY_LOCK:
        aliases = {
            "FeatureExtractor": FeatureExtractor,
            "LinearClassifier": LinearClassifier,
            "SupConResNet": SupConResNet,
        }
        previous: Dict[str, Any] = {}
        missing = object()
        for name, value in aliases.items():
            previous[name] = getattr(__main__, name, missing)
            setattr(__main__, name, value)
        try:
            yield
        finally:
            for name, value in previous.items():
                if value is missing:
                    delattr(__main__, name)
                else:
                    setattr(__main__, name, value)


def save_checkpoint(path, encoder: torch.nn.Module, classifier: torch.nn.Module,
                    metadata: Optional[Mapping[str, Any]] = None) -> Path:
    """Save a release-format checkpoint bundle."""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "architecture": ARCHITECTURE_NAME,
        "encoder": encoder.state_dict(),
        "classifier": classifier.state_dict(),
        "metadata": dict(metadata or {}),
    }
    torch.save(payload, output)
    return output


def load_into_model(model: DELOS, path, map_location="cpu") -> Dict[str, Any]:
    """Load a release checkpoint bundle into a DELOS model."""
    payload = torch.load(str(path), map_location=map_location, weights_only=True)
    if not isinstance(payload, Mapping):
        raise ValueError("not a DELOS checkpoint bundle: {}".format(path))
    for key in ("encoder", "classifier"):
        if key not in payload:
            raise ValueError(
                "checkpoint {} is missing the '{}' state dict".format(path, key)
            )
    version = payload.get("format_version")
    if version is not None and version != CHECKPOINT_FORMAT_VERSION:
        raise ValueError(
            "unsupported checkpoint format version {} in {} (expected {})".format(
                version, path, CHECKPOINT_FORMAT_VERSION
            )
        )
    architecture = payload.get("architecture")
    if architecture is not None and architecture != ARCHITECTURE_NAME:
        raise ValueError(
            "unsupported architecture {!r} in {} (expected {!r})".format(
                architecture, path, ARCHITECTURE_NAME
            )
        )
    model.encoder.load_state_dict(payload["encoder"])
    model.classifier.load_state_dict(payload["classifier"])
    return dict(payload.get("metadata", {}))


def load_delos(path, map_location="cpu") -> Tuple[DELOS, Dict[str, Any]]:
    """Build a DELOS inference model from a release checkpoint bundle."""
    model = DELOS()
    metadata = load_into_model(model, path, map_location=map_location)
    model.eval()
    return model, metadata


def load_legacy_pickle(encoder_path, classifier_path, map_location="cpu"):
    """Load the original full-object pickles (migration only)."""
    with _legacy_class_shims():
        encoder = torch.load(str(encoder_path), map_location=map_location,
                             weights_only=False)
        classifier = torch.load(str(classifier_path), map_location=map_location,
                                weights_only=False)
    return encoder, classifier


def _encoder_state_dict(contrastive_model: torch.nn.Module) -> Dict[str, torch.Tensor]:
    """Extract a clean encoder state dict from a legacy contrastive model."""
    state = {}
    for key, value in contrastive_model.state_dict().items():
        if not key.startswith(ENCODER_PREFIX):
            continue
        short = key[len(ENCODER_PREFIX):]
        if short.startswith(UNUSED_ENCODER_PREFIXES):
            continue
        state[short] = value
    return state


def convert_legacy(encoder_path, classifier_path, output_path,
                   metadata: Optional[Mapping[str, Any]] = None,
                   map_location="cpu") -> Path:
    """Convert legacy full-object pickles into a release checkpoint bundle."""
    encoder_model, classifier_model = load_legacy_pickle(
        encoder_path, classifier_path, map_location=map_location
    )
    encoder = DELOSEncoder()
    encoder.load_state_dict(_encoder_state_dict(encoder_model))
    classifier = DELOSClassifier()
    classifier.load_state_dict(classifier_model.state_dict())
    meta = {
        "architecture": ARCHITECTURE_NAME,
        "input_bins": 4096,
        "feature_dim": 2048,
        "n_views": 100,
        "normalization": "per-folded-curve z-score",
        "note": "Converted from the legacy full-object pickle of the "
                "development code; migration helper only.",
        "source_encoder": str(encoder_path),
        "source_classifier": str(classifier_path),
    }
    meta.update(dict(metadata or {}))
    return save_checkpoint(output_path, encoder, classifier, metadata=meta)


__all__ = [
    "ARCHITECTURE_NAME",
    "CHECKPOINT_FORMAT_VERSION",
    "convert_legacy",
    "load_delos",
    "load_into_model",
    "load_legacy_pickle",
    "save_checkpoint",
]
