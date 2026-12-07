"""Tests of the full training run."""
import os

import numpy as np
import pytest

from delos.model import load_delos
from delos.train import TrainConfig, train
from delos.train.dataset import PairDataset

from helpers import write_pairs_dir


def test_dataset_shape(tmp_path):
    write_pairs_dir(str(tmp_path), n_files=2, n_views=2)
    dataset = PairDataset(str(tmp_path), expected_views=2)
    views, label = dataset[0]
    assert len(views) == 2
    assert views[0].shape == (1, 4096)
    assert label.shape == (1,)


def test_dataset_rejects_wrong_view_count(tmp_path):
    write_pairs_dir(str(tmp_path), n_files=1, n_views=2)
    with pytest.raises(ValueError):
        PairDataset(str(tmp_path), expected_views=3)


def test_train_one_epoch_and_checkpoint(tmp_path):
    train_dir = tmp_path / "train"
    valid_dir = tmp_path / "valid"
    write_pairs_dir(str(train_dir), n_files=2, n_views=2, seed=1)
    write_pairs_dir(str(valid_dir), n_files=2, n_views=2, seed=2)
    cfg = TrainConfig(
        train_dir=str(train_dir),
        valid_dir=str(valid_dir),
        n_views=2,
        batch_size=2,
        epochs=1,
        num_workers=0,
        device="cpu",
        output_dir=str(tmp_path / "run"),
        log_every=0,
    )
    summary = train(cfg, log=lambda *args, **kwargs: None)
    assert summary["epochs_run"] == 1
    assert np.isfinite(summary["best_val_view_accuracy"])
    checkpoint = os.path.join(str(tmp_path), "run", "delos.pt")
    assert os.path.exists(checkpoint)
    assert os.path.exists(os.path.join(str(tmp_path), "run", "history.csv"))

    model, metadata = load_delos(checkpoint)
    assert metadata["epoch"] == 1
    assert "config" in metadata
    import torch
    with torch.no_grad():
        scores = model(torch.zeros(2, 1, 4096))
    assert scores.shape == (2, 1)


def test_train_rejects_missing_data(tmp_path):
    cfg = TrainConfig(train_dir=str(tmp_path / "missing"),
                      valid_dir=str(tmp_path / "missing"),
                      device="cpu", epochs=1, num_workers=0,
                      output_dir=str(tmp_path / "run"))
    with pytest.raises(FileNotFoundError):
        train(cfg, log=lambda *args, **kwargs: None)
