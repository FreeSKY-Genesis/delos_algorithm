"""Command line interface for DELOS training.

Example
-------
    python -m delos.train.cli --train-dir data/train --valid-dir data/valid \
        --output-dir runs/delos

Values not stated in the paper are documented defaults; they are not the
authors' tuned configuration.
"""
from __future__ import annotations

import argparse
import ast
import sys

from .config import load_train_config
from .loop import train


def _parse_overrides(items):
    overrides = {}
    for item in items or []:
        if "=" not in item:
            raise SystemExit("--set expects KEY=VALUE, got {!r}".format(item))
        key, value = item.split("=", 1)
        try:
            value = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            lowered = value.strip().lower()
            if lowered in ("true", "false"):
                value = lowered == "true"
        overrides[key.strip()] = value
    return overrides


def build_parser():
    parser = argparse.ArgumentParser(
        prog="delos-train", description="Train the DELOS network."
    )
    parser.add_argument("--train-dir", required=True, help="directory with transit/noise pair FITS files")
    parser.add_argument("--valid-dir", required=True, help="validation pair directory")
    parser.add_argument("--output-dir", default=None, help="run directory")
    parser.add_argument("--config", default=None, help="YAML training configuration")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--device", default=None, help="cuda, cuda:0 or cpu")
    parser.add_argument("--set", action="append", metavar="KEY=VALUE",
                        help="override one configuration key")
    parser.add_argument("--quiet", action="store_true")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    overrides = _parse_overrides(args.set)
    if args.epochs is not None:
        overrides["epochs"] = args.epochs
    if args.batch_size is not None:
        overrides["batch_size"] = args.batch_size
    if args.device is not None:
        overrides["device"] = args.device
    try:
        cfg = load_train_config(args.config, overrides)
        cfg.train_dir = args.train_dir
        cfg.valid_dir = args.valid_dir
        if args.output_dir is not None:
            cfg.output_dir = args.output_dir
        log = (lambda *a, **k: None) if args.quiet else print
        summary = train(cfg, log=log)
    except (ValueError, FileNotFoundError, ImportError) as exc:
        print("delos-train: error: {}".format(exc), file=sys.stderr)
        return 2
    log("done: best validation view accuracy {:.4f} at epoch {}".format(
        summary["best_val_view_accuracy"], summary["best_epoch"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
