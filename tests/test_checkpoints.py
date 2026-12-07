"""Tests of the checkpoint bundle format."""
import pytest
import torch

from delos.model import (
    CHECKPOINT_FORMAT_VERSION,
    DELOS,
    load_delos,
    load_into_model,
    save_checkpoint,
)


def test_save_writes_bundle(tmp_path):
    model = DELOS()
    path = save_checkpoint(tmp_path / "nested" / "model.pt", model.encoder,
                           model.classifier, metadata={"note": "test"})
    payload = torch.load(path, map_location="cpu", weights_only=True)
    assert payload["format_version"] == CHECKPOINT_FORMAT_VERSION
    assert set(payload) == {"format_version", "architecture", "encoder",
                            "classifier", "metadata"}
    assert payload["metadata"]["note"] == "test"


def test_load_into_model(tmp_path):
    source = DELOS()
    path = save_checkpoint(tmp_path / "model.pt", source.encoder, source.classifier)
    model = DELOS()
    metadata = load_into_model(model, path)
    assert metadata == {}
    for key, value in source.encoder.state_dict().items():
        assert torch.equal(model.encoder.state_dict()[key], value)


def test_load_delos_returns_eval_model(tmp_path):
    source = DELOS()
    path = save_checkpoint(tmp_path / "model.pt", source.encoder, source.classifier,
                           metadata={"epoch": 3})
    model, metadata = load_delos(path)
    assert metadata["epoch"] == 3
    assert model.training is False


def test_missing_checkpoint_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_delos(tmp_path / "missing.pt")


def test_non_bundle_file_raises(tmp_path):
    path = tmp_path / "other.pt"
    torch.save({"something": 1}, path)
    with pytest.raises(ValueError):
        load_delos(path)
