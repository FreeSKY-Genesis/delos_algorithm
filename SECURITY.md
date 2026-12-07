# Security policy

## Supported versions

The latest release on the `main` branch is supported with security fixes.

## Reporting a vulnerability

Please do not open a public issue for a security problem.  Report it privately
to the maintainers through the contact addresses in
[docs/collaboration.md](docs/collaboration.md), including a description, the
affected version or commit, and a minimal reproduction if possible.  We will
acknowledge the report and keep you informed of the fix.

## Scope

This repository contains training and inference code only.  It does not ship
datasets, weights or a service.  Never run untrusted pickled checkpoints:
loading legacy full-object pickles can execute arbitrary code; checkpoints
saved by this code use state dictionaries loaded with `weights_only=True`.
