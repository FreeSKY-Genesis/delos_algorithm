# Training

## Data

Training expects two flat directories of FITS pair files:

```text
data/train/*.fit
data/valid/*.fit
```

All views of one source must stay in the same split.  The pair format is
described in [data_format.md](data_format.md).  This release does not include
the simulator that generates such pairs; users provide their own simulated or
processed light curves.

## Two-stage loop

Each batch contains `batch_size` pairs, each pair with `n_views` folded light
curves and one label.  For every batch:

1. concatenate all views and run the encoder and projection head;
2. compute the supervised contrastive loss over the views of each pair and
   update the encoder and projection head;
3. freeze the encoder, compute the encoder features of the same views, and
   update the classifier with binary cross-entropy.

The validation metrics are per-view accuracy, per-pair accuracy (mean score of
the views) and ROC AUC.  The best checkpoint is kept according to the per-view
validation accuracy.

## Optimiser and schedule

The two stages use Adam with betas (0.9, 0.999), eps 1e-8 and no weight
decay, a linear learning-rate warm-up over two epochs, and early stopping with
a patience of five epochs.  The manuscript states that warm-up and early
stopping were used but does not give their lengths; these values are release
defaults.  The batch size counts pairs (32 pairs per training batch, i.e. 32 x
100 views); the inference batch of 128 light curves used for the paper's
runtime measurements is not part of this release.

## Hyperparameters

Values stated in the manuscript are used where it states them: 32 pairs per
training batch, contrastive temperature 0.07, 100 views per pair, 4096 bins,
2048-d features and 14 epochs.  Values the manuscript does not state (learning
rates 8e-5 and 1e-5, two warm-up epochs, no weight decay, early-stopping
patience of five epochs) are documented release defaults, not the authors'
tuned values.  See [../configs/train.yaml](../configs/train.yaml).

## Command line

```bash
delos-train --train-dir data/train --valid-dir data/valid \
    --output-dir runs/delos --config configs/train.yaml
```

Useful overrides: `--epochs`, `--batch-size`, `--device cpu`, and repeated
`--set key=value` entries such as `--set n_views=100`.

## Python API

```python
from delos.train import TrainConfig, train

cfg = TrainConfig(train_dir="data/train", valid_dir="data/valid",
                  output_dir="runs/delos", device="cuda")
summary = train(cfg)
```

The run directory receives `delos.pt`, `history.csv` and `summary.json`.
