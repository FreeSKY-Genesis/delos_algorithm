"""Tests of the DELOS training loop on a tiny synthetic dataset.

The helper below writes the same FITS pair layout that the training dataset
expects (labels in HDU 1, one column per view in HDU 2); it is deliberately
plain astropy and contains no simulator code.
"""
import os

import numpy as np
import pytest
import torch
from astropy.io import fits

from delos.train import TrainConfig, train
from delos.train.dataset import PairDataset


def write_pair_file(path, views, labels):
    """Write one pair file in the DELOS training format."""
    views = np.asarray(views, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.float32)
    primary = fits.PrimaryHDU()
    label_hdu = fits.BinTableHDU.from_columns(
        [fits.Column(name="labels", format="E", array=labels)]
    )
    columns = [
        fits.Column(name="lc{}".format(index + 1), format="E", array=views[index])
        for index in range(views.shape[0])
    ]
    table_hdu = fits.BinTableHDU.from_columns(columns)
    fits.HDUList([primary, label_hdu, table_hdu]).writeto(str(path), overwrite=True)


def _write_pairs(directory, n_files=2, n_views=2, n_bins=4096, seed=0):
    os.makedirs(directory, exist_ok=True)
    rng = np.random.default_rng(seed)
    for index in range(n_files):
        views = rng.normal(size=(n_views, n_bins)).astype(np.float32)
        label = float(index % 2)
        write_pair_file(
            os.path.join(directory, "pair_{:03d}.fit".format(index)),
            views, (label, label),
        )


def test_dataset_shape(tmp_path):
    _write_pairs(str(tmp_path), n_files=2, n_views=2)
    dataset = PairDataset(str(tmp_path), expected_views=2)
    views, label = dataset[0]
    assert len(views) == 2
    assert views[0].shape == (1, 4096)
    assert label.shape == (1,)


def test_dataset_rejects_wrong_view_count(tmp_path):
    _write_pairs(str(tmp_path), n_files=1, n_views=2)
    with pytest.raises(ValueError):
        PairDataset(str(tmp_path), expected_views=3)


def test_train_one_epoch(tmp_path):
    train_dir = tmp_path / "train"
    valid_dir = tmp_path / "valid"
    _write_pairs(str(train_dir), n_files=2, seed=1)
    _write_pairs(str(valid_dir), n_files=2, seed=2)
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
    assert os.path.exists(os.path.join(str(tmp_path), "run", "delos.pt"))
    assert os.path.exists(os.path.join(str(tmp_path), "run", "history.csv"))
