# Testing

```bash
pip install -e ".[train,dev]"
pytest -q
```

The suite covers the network shapes, the supervised contrastive loss, the
checkpoint round trip, the dataset layout and a full one-epoch training run on
tiny FITS pairs written by the test helper.  It does not require the simulator,
detrending or search modules.
