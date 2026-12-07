"""Edge-case and validation tests for the public release."""

import math

import numpy as np
import pytest
import torch
from astropy.io import fits
from helpers import write_pair_file, write_pairs_dir
from torch.utils.data import DataLoader

from delos.model import DELOS, SupConLoss, load_delos, save_checkpoint
from delos.train import TrainConfig, train
from delos.train.cli import main as cli_main
from delos.train.config import load_train_config
from delos.train.dataset import PairDataset, collate_pairs
from delos.train.evaluate import classification_metrics, predict_scores
from delos.utils import resolve_device, set_seed

VALID = dict(
    train_dir="data/train",
    valid_dir="data/valid",
    batch_size=2,
    epochs=1,
    num_workers=0,
    device="cpu",
    output_dir="runs/test",
)


@pytest.mark.parametrize("key,value", [
    ("n_views", 0),
    ("input_bins", 0),
    ("feature_dim", 4096),
    ("projection_dim", 0),
    ("batch_size", 1),
    ("epochs", 0),
    ("temperature", 0.0),
    ("base_temperature", -0.1),
    ("lr_contrastive", 0.0),
    ("lr_classifier", -1e-5),
    ("weight_decay", -0.1),
    ("warmup_epochs", -1),
    ("early_stopping_patience", 0),
    ("num_workers", -1),
    ("log_every", -1),
    ("device", ""),
    ("checkpoint_name", ""),
])
def test_invalid_config_values(key, value):
    kwargs = dict(VALID)
    kwargs[key] = value
    with pytest.raises(ValueError):
        TrainConfig(**kwargs)


def test_invalid_config_yaml(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("batch_size: 1\nepochs: 0\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_train_config(str(path))


def test_config_yaml_must_be_a_mapping(tmp_path):
    path = tmp_path / "list.yaml"
    path.write_text("- one\n- two\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_train_config(str(path))


def test_mutated_config_is_revalidated(tmp_path):
    cfg = TrainConfig(**VALID)
    cfg.batch_size = 1
    with pytest.raises(ValueError):
        train(cfg, log=lambda *a, **k: None)


def test_malformed_pair_file_raises(tmp_path):
    bad = tmp_path / "bad.fit"
    bad.write_text("this is not a FITS file", encoding="utf-8")
    dataset = PairDataset(str(tmp_path))
    with pytest.raises(ValueError):
        dataset[0]


def test_pair_file_without_view_table_raises(tmp_path):
    path = tmp_path / "two_hdus.fit"
    labels = fits.BinTableHDU.from_columns(
        [fits.Column(name="labels", format="E", array=np.array([1.0, 1.0], dtype=np.float32))]
    )
    fits.HDUList([fits.PrimaryHDU(), labels]).writeto(path)
    dataset = PairDataset(str(tmp_path))
    with pytest.raises(ValueError):
        dataset[0]


def test_pair_file_without_labels_raises(tmp_path):
    path = tmp_path / "no_labels.fit"
    table = fits.BinTableHDU.from_columns(
        [fits.Column(name="lc1", format="E", array=np.zeros(4096, dtype=np.float32))]
    )
    fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU(), table]).writeto(path)
    dataset = PairDataset(str(tmp_path))
    with pytest.raises(ValueError):
        dataset[0]


def test_inconsistent_views_in_second_file_raises(tmp_path):
    write_pair_file(tmp_path / "a.fit", np.zeros((2, 4096)), (1.0, 1.0))
    write_pair_file(tmp_path / "b.fit", np.zeros((3, 4096)), (0.0, 0.0))
    dataset = PairDataset(str(tmp_path), expected_views=2)
    assert len(dataset[0][0]) == 2
    with pytest.raises(ValueError):
        dataset[1]


def test_collate_empty_batch_raises():
    with pytest.raises(ValueError):
        collate_pairs([])


def test_checkpoint_missing_encoder_or_classifier_raises(tmp_path):
    path = tmp_path / "partial.pt"
    torch.save({"format_version": 1}, path)
    with pytest.raises(ValueError):
        load_delos(path)


def test_checkpoint_wrong_format_version_raises(tmp_path):
    model = DELOS()
    path = save_checkpoint(tmp_path / "model.pt", model.encoder, model.classifier)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    payload["format_version"] = 99
    torch.save(payload, path)
    with pytest.raises(ValueError):
        load_delos(path)


def test_checkpoint_wrong_architecture_raises(tmp_path):
    model = DELOS()
    path = save_checkpoint(tmp_path / "model.pt", model.encoder, model.classifier)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    payload["architecture"] = "something-else"
    torch.save(payload, path)
    with pytest.raises(ValueError):
        load_delos(path)


def test_encoder_rejects_wrong_number_of_bins():
    model = DELOS()
    with pytest.raises(ValueError):
        model(torch.zeros(2, 1, 1024))


def test_loss_rejects_invalid_temperature_and_mode():
    with pytest.raises(ValueError):
        SupConLoss(temperature=0.0)
    with pytest.raises(ValueError):
        SupConLoss(contrast_mode="invalid")


def test_metrics_handle_ties():
    metrics = classification_metrics(
        np.array([0.1, 0.4, 0.4, 0.9]), np.array([0, 0, 1, 1])
    )
    assert 0.0 <= metrics["auc"] <= 1.0
    assert np.isfinite(metrics["accuracy"])


def test_seed_is_reproducible():
    set_seed(7)
    first = torch.rand(4)
    set_seed(7)
    second = torch.rand(4)
    assert torch.equal(first, second)


def test_cli_reports_invalid_override(tmp_path, capsys):
    code = cli_main([
        "--train-dir", str(tmp_path), "--valid-dir", str(tmp_path),
        "--set", "not_a_key=1",
    ])
    captured = capsys.readouterr()
    assert code == 2
    assert "not_a_key" in captured.err


def test_cli_reports_non_numeric_override(tmp_path, capsys):
    code = cli_main([
        "--train-dir", str(tmp_path), "--valid-dir", str(tmp_path),
        "--set", "n_views=abc",
    ])
    captured = capsys.readouterr()
    assert code == 2
    assert "n_views" in captured.err


def test_cuda_fallback_is_logged(tmp_path):
    train_dir = tmp_path / "train"
    valid_dir = tmp_path / "valid"
    write_pairs_dir(str(train_dir), n_files=2, n_views=2, seed=3)
    write_pairs_dir(str(valid_dir), n_files=2, n_views=2, seed=4)
    cfg = TrainConfig(
        train_dir=str(train_dir),
        valid_dir=str(valid_dir),
        n_views=2,
        batch_size=2,
        epochs=1,
        num_workers=0,
        device="cuda",
        output_dir=str(tmp_path / "run"),
        log_every=0,
    )
    messages = []
    train(cfg, log=messages.append)
    assert any("CUDA requested" in message for message in messages)


def test_predict_scores_empty_loader():
    loader = DataLoader([], batch_size=2, collate_fn=collate_pairs)
    view_scores, pair_scores, labels = predict_scores(
        DELOS().eval(), DELOS().classifier, loader, device="cpu"
    )
    assert view_scores.shape == (0,)
    assert pair_scores.shape == (0,)
    assert labels.shape == (0,)


def test_metrics_empty_returns_nan():
    metrics = classification_metrics(np.array([]), np.array([]))
    assert math.isnan(metrics["accuracy"])
    assert math.isnan(metrics["auc"])
    assert metrics["n"] == 0


def test_supcon_single_class_is_finite():
    loss = SupConLoss(temperature=0.07)(
        torch.randn(2, 2, 128), torch.ones(2)
    )
    assert torch.isfinite(loss)


def test_resolve_device_fallbacks():
    assert resolve_device("cpu") == "cpu"
    assert resolve_device("definitely-not-a-device") == "cpu"


def test_collate_inconsistent_view_counts_raises():
    sample_a = ([torch.zeros(1, 4096), torch.zeros(1, 4096)], torch.tensor([1.0]))
    sample_b = ([torch.zeros(1, 4096)], torch.tensor([0.0]))
    with pytest.raises(ValueError):
        collate_pairs([sample_a, sample_b])


def test_dataset_uses_first_label_value(tmp_path):
    write_pair_file(tmp_path / "a.fit", np.zeros((2, 16)), (1.0, 1.0))
    dataset = PairDataset(str(tmp_path), expected_views=2)
    _views, label = dataset[0]
    assert label.item() == 1.0


def test_supcon_is_numerically_stable_with_large_logits():
    features = torch.randn(4, 3, 128) * 100.0
    loss = SupConLoss(temperature=0.07)(features, torch.tensor([0.0, 1.0, 0.0, 1.0]))
    assert torch.isfinite(loss)
