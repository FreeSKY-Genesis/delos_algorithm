"""Shared helpers for the test suite (plain astropy, no simulator code)."""
import os

import numpy as np
from astropy.io import fits


def write_pair_file(path, views, labels, metadata=None):
    """Write one FITS pair file in the DELOS training format."""
    views = np.asarray(views, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.float32)
    if views.ndim == 1:
        views = views[None, :]

    primary = fits.PrimaryHDU()
    for key, value in (metadata or {}).items():
        try:
            primary.header[str(key).upper()[:8]] = value
        except (ValueError, TypeError):
            continue
    label_hdu = fits.BinTableHDU.from_columns(
        [fits.Column(name="labels", format="E", array=labels)]
    )
    columns = [
        fits.Column(name="lc{}".format(index + 1), format="E", array=views[index])
        for index in range(views.shape[0])
    ]
    table_hdu = fits.BinTableHDU.from_columns(columns)
    fits.HDUList([primary, label_hdu, table_hdu]).writeto(str(path), overwrite=True)


def write_pairs_dir(directory, n_files=2, n_views=2, n_bins=4096, seed=0):
    """Write a small directory of pair files for dataset and training tests."""
    os.makedirs(directory, exist_ok=True)
    rng = np.random.default_rng(seed)
    for index in range(n_files):
        views = rng.normal(size=(n_views, n_bins)).astype(np.float32)
        label = float(index % 2)
        write_pair_file(
            os.path.join(directory, "pair_{:03d}.fit".format(index)),
            views, (label, label),
        )
