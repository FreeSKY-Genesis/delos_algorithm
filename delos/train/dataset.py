"""Dataset for DELOS training pairs.

Each FITS file holds one pair: HDU 1 carries a two-value label array and
HDU 2 carries n_views columns (lc1 ... lcN), each a 4096-bin folded light
curve normalised to zero mean and unit standard deviation (the z-score
normalisation of Sect. 2.1.4 of the paper).  The loader returns the list of views and the class label, which
is what the two-stage training loop expects.
"""
from __future__ import annotations

import os
from typing import List, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


def _read_fits(path: str):
    from astropy.io import fits

    with fits.open(path) as hdul:
        labels = np.asarray(hdul[1].data["labels"], dtype=np.float32)
        table = hdul[2]
        views = [np.asarray(table.data[name], dtype=np.float32)
                 for name in table.columns.names]
    return views, float(labels[0])


class PairDataset(Dataset):
    """One sample = one pair file (n_views light curves and a class label)."""

    def __init__(self, root_dir: str, expected_views: int | None = None):
        self.root_dir = str(root_dir)
        if not os.path.isdir(self.root_dir):
            raise FileNotFoundError("pair directory not found: {}".format(self.root_dir))
        self.files = sorted(
            os.path.join(self.root_dir, name)
            for name in os.listdir(self.root_dir)
            if name.lower().endswith((".fit", ".fits"))
        )
        if not self.files:
            raise FileNotFoundError("no FITS pair files in {}".format(self.root_dir))
        if expected_views is not None:
            _views, _label = _read_fits(self.files[0])
            if len(_views) != expected_views:
                raise ValueError(
                    "{} holds {} views per pair, expected {}".format(
                        self.files[0], len(_views), expected_views
                    )
                )

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        views, label = _read_fits(self.files[index])
        return [torch.from_numpy(view.reshape(1, -1)) for view in views], torch.tensor([label])


def collate_pairs(batch):
    """Collate samples into a list of per-view tensors plus labels."""
    n_views = len(batch[0][0])
    images = [
        torch.stack([sample[0][view_index] for sample in batch])
        for view_index in range(n_views)
    ]
    labels = torch.stack([sample[1] for sample in batch]).view(-1)
    return images, labels


def make_loader(root_dir: str, *, batch_size: int = 32, n_views: int = 100,
                shuffle: bool = True, num_workers: int = 4):
    dataset = PairDataset(root_dir, expected_views=n_views)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_pairs,
        pin_memory=torch.cuda.is_available(),
    )
