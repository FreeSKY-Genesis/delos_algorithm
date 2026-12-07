# Testing

```bash
pip install -e ".[train,dev]"
pytest -q
```

The suite collects 35 tests:

| File | Area |
| --- | --- |
| tests/test_model.py | encoder and classifier shapes, projection normalisation, forward pass, supervised contrastive loss behaviour, checkpoint round trip |
| tests/test_checkpoints.py | checkpoint bundle keys, load-into-model, eval mode, invalid and missing files |
| tests/test_config.py | defaults, YAML loading, unknown keys, CLI overrides |
| tests/test_dataset.py | FITS pair dataset, wrong view count, missing/empty directories, collate and loader batching |
| tests/test_evaluate.py | accuracy, ROC AUC, FPR/TPR and per-view/per-pair scoring |
| tests/test_train.py | one full training epoch, checkpoint output, metadata, missing data error |
| tests/test_cli.py | argument parsing, overrides, a one-epoch CLI run and help |
| tests/conftest.py, tests/helpers.py | import paths and plain-astropy FITS pair writer |

The tests do not require the simulator, detrending or search modules.  CI runs
the suite on Ubuntu with Python 3.9 and 3.11 and builds the CPU Docker image.
