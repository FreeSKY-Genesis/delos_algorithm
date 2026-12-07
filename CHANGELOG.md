# Changelog

## 1.0.0 - 2026-12-07

First public release of the DELOS network and training code.

* delos.model - encoder, projection head, classifier, supervised contrastive
  loss and versioned checkpoint bundles (no pickled code).
* delos.train - dataset loader for FITS pairs, two-stage contrastive +
  classification training loop, evaluation metrics and command-line interface.
* Versioned checkpoints, configuration files, documentation and tests.
* Scope: the simulator, detrending and search/inference modules of the full
  DELOS pipeline are not part of this release; collaboration on the framework
  and on applications to other signal populations is welcome.
