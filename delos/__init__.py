"""DELOS network and training framework.

This release contains the parts of DELOS that implement the contrastive
network and its training:

* delos.model  encoder, projection head, classifier, supervised contrastive
  loss and versioned checkpoint utilities
* delos.train  two-stage supervised-contrastive training loop, dataset loader,
  evaluation and command line interface
* delos.utils  seeding, device selection and JSON output helpers

The simulator, detrending and search modules of the full DELOS pipeline are not
part of this release; see docs/collaboration.md.  The package is organised so
that the network and the training code can be reused, retrained or extended for
other signal populations and detection problems.
"""

__version__ = "1.0.0"

__all__ = ["__version__"]
