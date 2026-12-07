<p align="center">
  <img src="assets/delos_logo.png" width="460" alt="DELOS">
</p>

<p align="center">
  <strong>A contrastive network and training framework for shallow transit searches</strong>
</p>

<p align="center">
  <a href="https://github.com/FreeSKY-Genesis/delos_algorithm/actions/workflows/ci.yml"><img alt="tests" src="https://github.com/FreeSKY-Genesis/delos_algorithm/actions/workflows/ci.yml/badge.svg"></a>
  <img alt="python" src="https://img.shields.io/badge/python-3.9%2B-blue">
  <img alt="pytorch" src="https://img.shields.io/badge/PyTorch-2.x-EE4C2C">
  <img alt="license" src="https://img.shields.io/badge/license-MIT-green">
  <img alt="tests" src="https://img.shields.io/badge/tests-35%20passing-brightgreen">
</p>

<p align="center">
  <a href="#overview">Overview</a> ·
  <a href="#network">Network</a> ·
  <a href="#training">Training</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#usage">Usage</a> ·
  <a href="#installation">Installation</a> ·
  <a href="#data-format">Data format</a> ·
  <a href="#customization">Customization</a> ·
  <a href="#scope">Scope</a> ·
  <a href="#documentation">Docs</a> ·
  <a href="#testing">Testing</a> ·
  <a href="#citation">Citation</a>
</p>

---

## Overview

DELOS is a contrastive deep-learning framework for identifying shallow, low-S/N
transit-like signals in photometric light curves.  A one-dimensional
convolutional encoder maps a phase-folded light curve to a 2048-dimensional
representation; a supervised contrastive loss organises transit and noise
views, and a small classifier turns the representation into a transit-likeness
score.

This repository is the public code release of the **network and training**
parts of DELOS.  It is meant for groups and individuals who want to use,
retrain or extend the contrastive framework: the network, the loss, the
checkpoint format and the two-stage training loop are here, and the data
contract is documented so that custom training pairs can be supplied.

| Included | Not included (team scientific core) |
| --- | --- |
| encoder, projection head and transit classifier | simulator for synthetic transit/noise pairs |
| supervised contrastive loss and checkpoint format | light-curve detrending pipeline |
| two-stage training loop, dataset loader, evaluation and CLI | search and inference code (periodogram, candidate selection) |
| configuration files, documentation and a 35-test suite | trained weights and intermediate checkpoints |

The simulator, detrending and search/inference modules remain part of the
team's scientific core and are not public.  We very much welcome collaboration
with individuals or teams interested in optimizing the underlying DELOS
framework, extending it to other signal populations (for example, longer
orbital periods), or applying DELOS to other faint-signal detection problems;
the simulator, detrending and search code can be shared with collaborators on
request.  See [docs/collaboration.md](docs/collaboration.md).

## Network

<p align="center">
  <img src="assets/network_overview.png" width="920" alt="DELOS network overview">
</p>

| Component | Architecture |
| --- | --- |
| Encoder | five 1D convolution blocks, 1 -> 16 -> 32 -> 64 -> 128 -> 256 channels, two Conv1d(k=5, p=2) per block, MaxPool1d(5, 2), batch normalisation, dropout 0.3; adaptive average pooling to 2048 features |
| Projection head | 2048 -> 2048 -> 128, L2-normalised, used by the contrastive loss during training only |
| Classifier | 2048 -> 512 -> 512 -> 1, batch normalisation and dropout, sigmoid transit-likeness score |
| Input | [batch, 1, 4096]: phase-folded, per-curve normalised light curve |

The network and loss live in `delos/model/`.  Checkpoints are self-contained
state-dict bundles (`format_version`, `architecture`, encoder, classifier and
metadata) and never contain pickled code.

Implementation notes: the manuscript describes the pooling stage as global
average pooling, while this release flattens the final feature map and applies
an adaptive average pool to 2048 values (the reference implementation); the
classifier is the equivalent single-logit sigmoid form of the manuscript's
two-class softmax.  See
[docs/paper_consistency.md](docs/paper_consistency.md) for the full mapping.

## Training

Each sample is one pair of `n_views` folded light curves with a transit/noise
label.  A training step updates both stages:

1. the encoder and projection head are optimised with the supervised
   contrastive loss over the views of each pair;
2. the encoder features are then used to update the classifier with binary
   cross-entropy.

Validation reports per-view accuracy, per-pair accuracy and ROC AUC; the best
checkpoint is kept according to per-view accuracy.  The run directory receives
`delos.pt`, `history.csv` and `summary.json`.

Manuscript-stated values are used where stated (32 pairs per training batch,
contrastive temperature 0.07, 100 views per pair, 4096 bins, 2048-d features,
14 epochs).  The two stages use Adam, a linear warm-up over two epochs, and
early stopping with a patience of five epochs; the manuscript states that
warm-up and early stopping were used but not their lengths, so these values and
the learning rates are documented release defaults, not the authors' tuned
values.  The batch size counts pairs (32 pairs, i.e. 32 x 100 views); the
paper's inference batch of 128 light curves is not part of this release.

## Quick start

```bash
git clone https://github.com/FreeSKY-Genesis/delos_algorithm.git
cd delos_algorithm
pip install -e ".[train]"

# data/train and data/valid must contain pair files (see Data format)
delos-train --train-dir data/train --valid-dir data/valid \
    --output-dir runs/delos --config configs/train.yaml
```

The same run from Python:

```python
from delos.train import TrainConfig, train

summary = train(TrainConfig(
    train_dir="data/train",
    valid_dir="data/valid",
    output_dir="runs/delos",
    device="cuda",
))
print(summary["best_val_view_accuracy"])
```

## Usage

### Train from a pair directory

```bash
delos-train --train-dir data/train --valid-dir data/valid \
    --output-dir runs/delos --config configs/train.yaml
```

Useful flags: `--epochs`, `--batch-size`, `--device cpu`, `--quiet`, and
repeated `--set key=value` overrides.

### Override configuration values

```bash
delos-train --train-dir data/train --valid-dir data/valid \
    --output-dir runs/delos \
    --set n_views=100 --set lr_contrastive=8e-5 --set device=cpu
```

### Load a checkpoint and score light curves

```python
import torch
from delos.model import load_delos

model, metadata = load_delos("runs/delos/delos.pt")
light_curves = torch.randn(8, 1, 4096)       # [batch, 1, 4096]
with torch.no_grad():
    scores = model(light_curves)             # [batch, 1], in [0, 1]
```

### Inspect a pair file

```python
import numpy as np
from astropy.io import fits

with fits.open("data/train/pair_000.fit") as hdul:
    labels = np.asarray(hdul[1].data["labels"])
    views = np.stack([hdul[2].data[name] for name in hdul[2].columns.names])
print(labels, views.shape)                   # (2,) (100, 4096)
```

### Embed the components in another pipeline

```python
from delos.model import DELOS, DELOSEncoder, SupConLoss
from delos.train import PairDataset, make_loader

encoder = DELOSEncoder()
dataset = PairDataset("data/train", expected_views=100)
```

## Installation

### From source (recommended)

```bash
git clone https://github.com/FreeSKY-Genesis/delos_algorithm.git
cd delos_algorithm
pip install -e ".[train]"
```

### Pick only what you need

| Extra | Adds | Use it for |
| --- | --- | --- |
| (none) | numpy, astropy, pyyaml, tqdm | reading and inspecting pair files |
| `train` | torch | training and inference |
| `dev` | pytest, pytest-cov | running the test suite |
| `all` | train + dev | development and CI |

### Docker (CPU)

```bash
docker build -t delos-algorithm .
docker run --rm -v "$PWD/data:/data" delos-algorithm \
    --train-dir /data/train --valid-dir /data/valid \
    --output-dir /runs --config configs/train.yaml
```

### Requirements

* Python 3.9 or newer, Linux or macOS
* PyTorch 2.x (CUDA is used automatically when available)
* CPUs only for the tests; a GPU is recommended for full-size training

## Data format

Each pair file is one FITS file with a primary HDU, a labels table in HDU 1
(two values: `(1, 1)` for a transit pair, `(0, 0)` for a noise pair) and one
`lc1 ... lcN` column per view in HDU 2, each with 4096 float32 values
(phase-folded and z-score normalised per curve: zero mean and unit standard
deviation, following Sect. 2.1.4 of the paper).  Keep all views of a source in
the same split.  The full description is in
[docs/data_format.md](docs/data_format.md).

This release does not include the simulator or preprocessing code; the pairs
must be prepared by the user.  The training code only depends on the layout
above.

## Customization

| File | Controls |
| --- | --- |
| `configs/train.yaml` | data paths, batch size, epochs, learning rates, temperature, output directory |
| `delos/train/config.py` | `TrainConfig` dataclass and YAML loading/validation |
| `delos/train/loop.py` | two-stage optimisation loop |
| `delos/model/delos.py` | encoder, projection head and classifier |
| `delos/model/losses.py` | supervised contrastive loss |

To change the architecture, edit the modules directly and retrain; the
checkpoint format stores state dictionaries, so new architectures should use a
new architecture name.  CLI `--set` overrides are applied after the YAML file.

## Scope and alternatives

DELOS is released as a contrastive framework, not as a turnkey transit
pipeline.  The network can be reused with any phase-folded representation that
follows the 4096-bin contract, and the training loop is independent of how the
pairs were generated.  It is complementary to classical transit searches (BLS,
TLS) and to supervised classifiers trained on pre-detected events: DELOS learns
a representation that can score folded light curves directly.

Honest limitations:

* Only the network and training code are public; the simulator, detrending and
  search/inference modules are not included.
* No trained weights are released.  Users must train on their own pairs, and
  performance depends on how closely those pairs match their target signals.
* Values not stated in the manuscript are release defaults, not the authors'
  tuned values.

Collaboration on the full framework (including sharing the simulator,
detrending and search code where appropriate) is welcome; see
[docs/collaboration.md](docs/collaboration.md).

## Documentation

| Document | Contents |
| --- | --- |
| [network](docs/network.md) | architecture, loss and checkpoint format |
| [training](docs/training.md) | data preparation, two-stage loop and hyperparameters |
| [data format](docs/data_format.md) | FITS pair layout |
| [testing](docs/testing.md) | test coverage and how to run it |
| [paper consistency](docs/paper_consistency.md) | mapping between the manuscript and this code |
| [collaboration](docs/collaboration.md) | release scope and how to collaborate |

## Testing

```bash
pip install -e ".[train,dev]"
pytest -q
```

The suite collects 35 tests: network shapes and output ranges, the supervised
contrastive loss, checkpoint round trips, configuration loading, the FITS pair
dataset and loader, evaluation metrics, a full one-epoch training run, and the
training CLI.  CI runs the suite on Ubuntu with Python 3.9 and 3.11 and builds
the CPU Docker image.

## Citation

If you use the DELOS network or training code, please cite the DELOS paper
(see [CITATION.cff](CITATION.cff)):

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
