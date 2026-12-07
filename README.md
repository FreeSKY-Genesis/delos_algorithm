# DELOS network and training framework

DELOS is a contrastive deep-learning framework for identifying shallow,
low-S/N transit-like signals in photometric light curves.  This repository is
the public code release of the **network and training** parts of DELOS: the
one-dimensional convolutional encoder, the projection head and transit
classifier, the supervised contrastive loss, checkpoint utilities, and the
two-stage training loop.

## Scope of this release

| Included | Not included (team scientific core) |
| --- | --- |
| DELOS encoder, projection head and classifier (`delos.model`) | simulator for synthetic transit/noise pairs |
| supervised contrastive loss and checkpoint format | light-curve detrending pipeline |
| two-stage training loop, dataset loader, evaluation and CLI (`delos.train`) | search and inference code (trial-period grid, score periodogram, candidate selection) |
| configuration files, documentation and tests | trained weights and intermediate checkpoints |

The simulator, detrending and search/inference components remain part of the
team's scientific core and are not part of this release.  We very much welcome
collaboration with individuals or teams interested in optimizing the underlying
DELOS framework, extending it to other signal populations (for example, longer
orbital periods), or applying DELOS to other faint-signal detection problems.
See [docs/collaboration.md](docs/collaboration.md) for how to get in touch.

The network is trained on phase-folded light curves, not on raw time series.
This release therefore expects the user to provide training pairs in the
documented FITS layout; it does not generate or preprocess light curves.

## Installation

Python 3.9 or newer.

```bash
git clone https://github.com/FreeSKY-Genesis/delos_algorithm.git
cd delos_algorithm
pip install -e ".[train]"      # network + training (PyTorch)
pip install -e ".[train,dev]"  # plus the test suite
```

The core package (numpy, astropy, pyyaml) is enough to read and inspect the
data format; PyTorch is only needed for training.

## Quick start

Prepare two directories of FITS pair files, one for training and one for
validation (see [docs/data_format.md](docs/data_format.md)):

```text
data/train/*.fit
data/valid/*.fit
```

Then train with the provided configuration:

```bash
delos-train --train-dir data/train --valid-dir data/valid \
    --output-dir runs/delos --config configs/train.yaml
```

or from Python:

```python
from delos.train import TrainConfig, train

cfg = TrainConfig(
    train_dir="data/train",
    valid_dir="data/valid",
    output_dir="runs/delos",
    device="cuda",
)
summary = train(cfg)
print(summary["best_val_view_accuracy"])
```

The run directory receives the best checkpoint (`delos.pt`), `history.csv`
and `summary.json`.  A checkpoint is a state-dict bundle, not a pickled model:

```python
from delos.model import load_delos
model, metadata = load_delos("runs/delos/delos.pt")
scores = model(light_curves)      # input [batch, 1, 4096], output [batch, 1]
```

## Network

| Component | Architecture |
| --- | --- |
| Encoder | five 1D convolution blocks (1 -> 16 -> 32 -> 64 -> 128 -> 256 channels), two Conv1d(k=5, p=2) per block, MaxPool1d(5, 2), batch normalisation, dropout 0.3; flattened features adaptively pooled to 2048 values |
| Projection head | 2048 -> 2048 -> 128, L2-normalised (used only for the contrastive loss) |
| Classifier | 2048 -> 512 -> 512 -> 1 with batch normalisation and dropout, sigmoid transit-likeness score |
| Input | 4096 phase bins, normalised per light curve |

## Training

The training follows the two-stage procedure of the paper.  Each sample is one
pair of `n_views` folded light curves with a transit/noise label.  The encoder
and projection head are optimised with the supervised contrastive loss over the
views of each pair; the encoder is then frozen and the classifier is updated
with binary cross-entropy on the encoder features.  One training step updates
both stages.

Values stated in the manuscript are used where it states them (32 pairs per
training batch, contrastive temperature 0.07, 100 views per pair, 4096 bins,
2048-d features, 14 epochs).  Values the manuscript does not state are
documented release defaults, not the authors' tuned values; see
[configs/train.yaml](configs/train.yaml).

Detailed notes are in [docs/network.md](docs/network.md) and
[docs/training.md](docs/training.md).

## Data format

Each FITS pair file contains three HDUs: a primary HDU, a labels table in
HDU 1 with two values (1, 1 for a transit pair and 0, 0 for a noise pair), and
one `lc1 ... lcN` column per view in HDU 2, each with 4096 float32 values
(phase-folded and normalised per curve).  The complete description, including
the expected directory split, is in
[docs/data_format.md](docs/data_format.md).

**This release does not include a simulator or a preprocessing pipeline.**
Users are expected to prepare the pairs from their own simulation or data
processing code.

## Repository layout

```text
delos/
  model/       encoder, classifier, projection, contrastive loss, checkpoints
  train/       dataset, training loop, evaluation, CLI
  utils/       seeding, devices, JSON output
configs/       training configuration
docs/          network, training, data format, collaboration
examples/      minimal training driver
tests/         model and training tests
```

## Tests

```bash
pip install -e ".[train,dev]"
pytest -q
```

## Citation

If you use the DELOS network or training code, please cite the DELOS paper
(see [CITATION.cff](CITATION.cff)).  A BibTeX entry is:

```bibtex
@article{DELOS2026,
  author  = {Liu, Qingtian and Ge, Jian and Yan, XingChen and Willis, Kevin and
             Yao, Xinyu and Hu, QuanQuan and Zhu, Jiapeng},
  title   = {{DELOS}: Contrastive deep learning for low-S/N blind transit
             searches in {Kepler} photometry},
  journal = {Astronomy \& Astrophysics},
  year    = {2026}
}
```

## License

MIT - see [LICENSE](LICENSE).

## Collaboration

The simulator, detrending and search/inference modules are not public.  We are
very happy to discuss collaborations with groups interested in the underlying
contrastive framework, longer-period or other signal populations, or
applications to other faint-signal detection problems.  Please open an issue or
contact the corresponding author; see
[docs/collaboration.md](docs/collaboration.md).
