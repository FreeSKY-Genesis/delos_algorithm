# Examples

`train_from_fits.py` trains the DELOS network on two directories of FITS pair
files.  Prepare the data first (see [../docs/data_format.md](../docs/data_format.md)):

```bash
python examples/train_from_fits.py \
    --train-dir data/train --valid-dir data/valid \
    --output-dir runs/delos --device cuda
```

The example does not generate any light curves: the simulator and the
detrending pipeline are not part of this release (see
[../docs/collaboration.md](../docs/collaboration.md)).
