"""Tests of the FITS pair dataset and loader."""
import os

import pytest
import torch

from delos.train.dataset import PairDataset, collate_pairs, make_loader

from helpers import write_pairs_dir


def test_dataset_length_and_item(tmp_path):
    write_pairs_dir(str(tmp_path), n_files=3, n_views=2)
    dataset = PairDataset(str(tmp_path), expected_views=2)
    assert len(dataset) == 3
    views, label = dataset[0]
    assert len(views) == 2
    assert views[0].shape == (1, 4096)
    assert label.shape == (1,)
    assert set(dataset.files) <= {os.path.join(str(tmp_path), name) for name in os.listdir(tmp_path)}


def test_collate_pairs_shapes(tmp_path):
    write_pairs_dir(str(tmp_path), n_files=2, n_views=3)
    dataset = PairDataset(str(tmp_path), expected_views=3)
    images, labels = collate_pairs([dataset[0], dataset[1]])
    assert len(images) == 3
    assert images[0].shape == (2, 1, 4096)
    assert labels.shape == (2,)
    assert labels.dtype == torch.float32


def test_make_loader_batches(tmp_path):
    write_pairs_dir(str(tmp_path), n_files=4, n_views=2)
    loader = make_loader(str(tmp_path), batch_size=2, n_views=2,
                         shuffle=False, num_workers=0)
    images, labels = next(iter(loader))
    assert len(images) == 2
    assert images[0].shape == (2, 1, 4096)
    assert labels.shape == (2,)


def test_wrong_view_count_raises(tmp_path):
    write_pairs_dir(str(tmp_path), n_files=1, n_views=2)
    with pytest.raises(ValueError):
        PairDataset(str(tmp_path), expected_views=3)


def test_missing_directory_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        PairDataset(str(tmp_path / "missing"))


def test_empty_directory_raises(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(FileNotFoundError):
        PairDataset(str(empty))
