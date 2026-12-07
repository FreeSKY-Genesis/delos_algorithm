"""Train DELOS on a directory of FITS pair files.

This example assumes that data/train and data/valid already contain pair files
in the layout of docs/data_format.md.  This release does not include the
simulator that generates them.
"""
import argparse

from delos.train import TrainConfig, load_train_config, train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-dir", required=True)
    parser.add_argument("--valid-dir", required=True)
    parser.add_argument("--output-dir", default="runs/delos")
    parser.add_argument("--config", default="configs/train.yaml")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    cfg = load_train_config(args.config)
    cfg.train_dir = args.train_dir
    cfg.valid_dir = args.valid_dir
    cfg.output_dir = args.output_dir
    if args.epochs is not None:
        cfg.epochs = args.epochs
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size
    if args.device is not None:
        cfg.device = args.device

    summary = train(cfg)
    print("best validation view accuracy: {:.4f} at epoch {}".format(
        summary["best_val_view_accuracy"], summary["best_epoch"]))


if __name__ == "__main__":
    main()
