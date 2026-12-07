# Contributing

Thanks for your interest in DELOS.

## Scope

This repository covers the DELOS network and training code only.  The
simulator, detrending and search/inference modules are not part of the public
release; contributions that add them are not accepted here.  If you are
interested in those parts or in a joint project, please contact the authors
(see [docs/collaboration.md](docs/collaboration.md)).

## Development workflow

* Python 3.9+, standard library typing, no build step.
* Add a test under tests/ for every behaviour change and run
  `pip install -e ".[train,dev]" && pytest -q`.
* Keep public functions documented with numpy-style docstrings.
* Do not commit generated data, checkpoints or personal paths.

## Third-party components

The supervised contrastive loss is derived from the SupContrast reference
implementation by Yonglong Tian (MIT licence).  PyTorch and astropy are
required dependencies.
