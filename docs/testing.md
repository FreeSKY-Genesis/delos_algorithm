# Testing

```bash
pip install -e ".[train,dev]"
pytest -q
# or all local gates (ruff, tests, shell, man page)
make check
```

The suite collects 88 tests:

| File | Area |
| --- | --- |
| tests/test_model.py | encoder and classifier shapes, projection normalization, forward pass, supervised contrastive loss behavior, checkpoint round trip |
| tests/test_checkpoints.py | checkpoint bundle keys, load-into-model, eval mode, invalid and missing files |
| tests/test_config.py | defaults, YAML loading, unknown keys, CLI overrides |
| tests/test_dataset.py | FITS pair dataset, wrong view count, missing/empty directories, collate and loader batching |
| tests/test_evaluate.py | accuracy, ROC AUC, FPR/TPR and per-view/per-pair scoring |
| tests/test_train.py | one full training epoch, checkpoint output, metadata, missing data error |
| tests/test_cli.py | argument parsing, overrides, a one-epoch CLI run and help |
| tests/test_robustness.py | invalid configuration values, malformed FITS files, inconsistent views, checkpoint format errors, loss and encoder validation, metrics with ties, seeding, CLI errors and CUDA fallback |
| tests/test_tools.py | JSON Schema consistency with TrainConfig, YAML validation, CLI/completion/man-page consistency, shell syntax, bash completion behavior, SVG and assets |
| tests/conftest.py, tests/helpers.py | import paths and plain-astropy FITS pair writer |

The tests do not require the simulator, detrending or search modules.  CI runs
the suite on Ubuntu with Python 3.9 and 3.11, installs fish for the completion
syntax test, runs Ruff and ShellCheck, checks the man page and builds the CPU
Docker image.
