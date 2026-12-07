"""Tests of the DELOS network, loss and checkpoint bundle."""
import numpy as np
import pytest
import torch

from delos.model import (
    DELOS,
    DELOSClassifier,
    DELOSContrastiveModel,
    DELOSEncoder,
    SupConLoss,
    load_delos,
    save_checkpoint,
)


def test_encoder_shapes():
    encoder = DELOSEncoder().eval()
    with torch.no_grad():
        features = encoder(torch.randn(2, 1, 4096))
    assert features.shape == (2, 2048)
    assert torch.isfinite(features).all()


def test_encoder_accepts_flat_input():
    encoder = DELOSEncoder().eval()
    with torch.no_grad():
        features = encoder(torch.randn(2, 4096))
    assert features.shape == (2, 2048)


def test_classifier_scores():
    classifier = DELOSClassifier().eval()
    with torch.no_grad():
        scores = classifier(torch.randn(3, 2048))
    assert scores.shape == (3, 1)
    assert ((scores >= 0) & (scores <= 1)).all()


def test_delos_forward():
    model = DELOS().eval()
    with torch.no_grad():
        scores = model(torch.randn(4, 1, 4096))
    assert scores.shape == (4, 1)
    assert ((scores >= 0) & (scores <= 1)).all()


def test_contrastive_model_normalises_projection():
    model = DELOSContrastiveModel().eval()
    with torch.no_grad():
        projected, features = model(torch.randn(4, 1, 4096))
    assert features.shape == (4, 2048)
    assert projected.shape == (4, 128)
    assert torch.allclose(projected.norm(dim=1), torch.ones(4), atol=1e-5)


def test_supcon_loss_prefers_consistent_views():
    loss = SupConLoss(temperature=0.07)
    labels = torch.tensor([0, 0, 1, 1])
    import torch.nn.functional as F

    base = F.normalize(torch.randn(4, 128), dim=-1)
    base[1] = base[0]
    base[3] = base[2]
    consistent = base.unsqueeze(1).repeat(1, 2, 1)
    random = F.normalize(torch.randn(4, 2, 128), dim=-1)
    value_consistent = loss(consistent, labels)
    value_random = loss(random, labels)
    assert torch.isfinite(value_consistent) and torch.isfinite(value_random)
    assert value_consistent.item() < value_random.item()


def test_checkpoint_round_trip(tmp_path):
    model = DELOS().eval()
    path = tmp_path / "model.pt"
    save_checkpoint(path, model.encoder, model.classifier,
                    metadata={"note": "test", "n_views": 100})
    loaded, metadata = load_delos(path)
    assert metadata["note"] == "test"
    x = torch.randn(2, 1, 4096)
    with torch.no_grad():
        assert torch.allclose(model(x), loaded(x), atol=1e-6)


def test_encoder_rejects_bad_feature_dim():
    with pytest.raises(ValueError):
        DELOSEncoder(feature_dim=1024)
