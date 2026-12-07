# Pair format

Training reads one FITS file per pair.  Each file has three HDUs:

| HDU | Content |
| --- | --- |
| 0 | primary HDU (metadata optional) |
| 1 | one column `labels` with two float values: (1, 1) for a transit pair, (0, 0) for a noise pair |
| 2 | one column per view: `lc1 ... lcN`, each with 4096 float32 values |

Every view is one phase-folded light curve binned to 4096 phase bins and
normalised per curve to zero mean and unit standard deviation (the z-score
normalisation of Sect. 2.1.4 of the paper).  The training loop
reads the first label value as the pair class and expects `n_views` columns
matching `configs/train.yaml`.

## Directory layout

```text
data/
  train/
    pair_000.fit
    ...
  valid/
    pair_000.fit
    ...
```

Keep all views of one source in a single file and do not split the views of a
source across training and validation.

## Inspecting a file

```python
from astropy.io import fits
import numpy as np

with fits.open("data/train/pair_000.fit") as hdul:
    labels = np.asarray(hdul[1].data["labels"])       # e.g. [1. 1.]
    views = np.stack([hdul[2].data[name] for name in hdul[2].columns.names])
print(labels, views.shape)                            # (2,) (100, 4096)
```

## Note

This release does not contain the simulator or any preprocessing code.  The
files must be produced by the user's own simulation or data-processing
pipeline; the training code is agnostic to how the views were created as long
as they follow the layout above.
