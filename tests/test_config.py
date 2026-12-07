"""Tests of the training configuration."""
import pytest

from delos.train import TrainConfig, load_train_config
from delos.train.config import config_dict


def test_default_values():
    cfg = TrainConfig()
    assert cfg.n_views == 100
    assert cfg.input_bins == 4096
    assert cfg.feature_dim == 2048
    assert cfg.batch_size == 32
    assert cfg.epochs == 14
    assert cfg.temperature == 0.07


def test_repository_config_loads():
    cfg = load_train_config("configs/train.yaml")
    assert cfg.n_views == 100
    assert cfg.n_views == 100 and cfg.input_bins == 4096


def test_yaml_override_and_call_overrides(tmp_path):
    path = tmp_path / "train.yaml"
    path.write_text("epochs: 3\nn_views: 4\n", encoding="utf-8")
    cfg = load_train_config(str(path))
    assert cfg.epochs == 3
    assert cfg.n_views == 4
    cfg = load_train_config(str(path), overrides={"epochs": 2})
    assert cfg.epochs == 2


def test_unknown_key_raises(tmp_path):
    path = tmp_path / "train.yaml"
    path.write_text("not_a_key: 1\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_train_config(str(path))
    with pytest.raises(ValueError):
        load_train_config(overrides={"not_a_key": 1})


def test_config_dict():
    payload = config_dict(TrainConfig(n_views=4))
    assert payload["n_views"] == 4
    assert "epochs" in payload
