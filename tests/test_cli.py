"""Tests of the training command line interface."""
import pytest
import torch

from delos.train import cli

from helpers import write_pairs_dir


def test_parser_defaults():
    args = cli.build_parser().parse_args(["--train-dir", "a", "--valid-dir", "b"])
    assert args.train_dir == "a"
    assert args.valid_dir == "b"
    assert args.epochs is None


def test_parse_overrides():
    overrides = cli._parse_overrides(["n_views=4", "epochs=2", "device=cpu"])
    assert overrides == {"n_views": 4, "epochs": 2, "device": "cpu"}


def test_cli_trains_one_epoch(tmp_path, capsys):
    train_dir = tmp_path / "train"
    valid_dir = tmp_path / "valid"
    write_pairs_dir(str(train_dir), n_files=2, n_views=2, seed=1)
    write_pairs_dir(str(valid_dir), n_files=2, n_views=2, seed=2)
    output_dir = tmp_path / "run"
    code = cli.main([
        "--train-dir", str(train_dir),
        "--valid-dir", str(valid_dir),
        "--output-dir", str(output_dir),
        "--epochs", "1",
        "--set", "n_views=2",
        "--set", "num_workers=0",
        "--set", "device=cpu",
        "--set", "log_every=0",
        "--quiet",
    ])
    assert code == 0
    assert (output_dir / "delos.pt").exists()
    assert (output_dir / "history.csv").exists()


def test_help_exits(capsys):
    with pytest.raises(SystemExit) as excinfo:
        cli.main(["--help"])
    assert excinfo.value.code == 0
