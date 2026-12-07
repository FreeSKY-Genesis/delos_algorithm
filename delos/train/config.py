"""Configuration for DELOS training.

Values stated in the manuscript are used where it states them: 32 pairs per
training batch (Sect. 2.2.2), contrastive temperature 0.07 (Sect. 2.2.5),
100 views per pair (Sect. 2.2.2), 4096 input bins (Sect. 2.1.3), a 2048-d
feature vector (Sect. 2.2.3) and 14 training epochs (the implementation appendix).  The
projection width of 128 is an implementation choice.  Values the manuscript
does not state (the two learning rates, warm-up length, weight decay and
early-stopping patience) are reasonable defaults, not the authors' tuned
values.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Dict

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None


@dataclass
class TrainConfig:
    # data
    train_dir: str = "data/train"
    valid_dir: str = "data/valid"
    n_views: int = 100                 # paper Sect. 2.2.2
    input_bins: int = 4096             # paper Sect. 2.1.3
    feature_dim: int = 2048            # paper Sect. 2.2.3
    projection_dim: int = 128          # implementation choice

    # optimization
    batch_size: int = 32               # pairs per batch (paper Sect. 2.2.2)
    epochs: int = 14                   # paper the implementation appendix
    temperature: float = 0.07          # paper Sect. 2.2.5
    base_temperature: float = 0.07     # release default
    lr_contrastive: float = 8e-5       # not stated in the paper
    lr_classifier: float = 1e-5        # not stated in the paper
    weight_decay: float = 0.0          # not stated in the paper
    warmup_epochs: int = 2             # not stated in the paper
    early_stopping_patience: int = 5   # not stated in the paper
    num_workers: int = 4
    seed: int = 0
    device: str = "cuda"               # falls back to cpu when unavailable
    output_dir: str = "runs/delos"
    checkpoint_name: str = "delos.pt"
    log_every: int = 10


    def __post_init__(self):
        self.validate()

    def validate(self) -> None:
        """Validate the configuration and raise ValueError on impossible values."""
        if not isinstance(self.train_dir, str) or not self.train_dir:
            raise ValueError("train_dir must be a non-empty path")
        if not isinstance(self.valid_dir, str) or not self.valid_dir:
            raise ValueError("valid_dir must be a non-empty path")
        if not isinstance(self.n_views, int) or self.n_views < 1:
            raise ValueError("n_views must be a positive integer")
        if not isinstance(self.input_bins, int) or self.input_bins < 1:
            raise ValueError("input_bins must be a positive integer")
        if self.feature_dim != 2048:
            raise ValueError("the DELOS encoder requires feature_dim = 2048")
        if not isinstance(self.projection_dim, int) or self.projection_dim < 1:
            raise ValueError("projection_dim must be a positive integer")
        if not isinstance(self.batch_size, int) or self.batch_size < 2:
            raise ValueError(
                "batch_size counts pairs per batch and must be at least 2; "
                "the batch normalization layers in the classifier require more "
                "than one pair per batch"
            )
        if not isinstance(self.epochs, int) or self.epochs < 1:
            raise ValueError("epochs must be a positive integer")
        if not isinstance(self.temperature, (int, float)) or self.temperature <= 0:
            raise ValueError("temperature must be a positive number")
        if not isinstance(self.base_temperature, (int, float)) or self.base_temperature <= 0:
            raise ValueError("base_temperature must be a positive number")
        if not isinstance(self.lr_contrastive, (int, float)) or self.lr_contrastive <= 0:
            raise ValueError("lr_contrastive must be a positive number")
        if not isinstance(self.lr_classifier, (int, float)) or self.lr_classifier <= 0:
            raise ValueError("lr_classifier must be a positive number")
        if not isinstance(self.weight_decay, (int, float)) or self.weight_decay < 0:
            raise ValueError("weight_decay must be a non-negative number")
        if not isinstance(self.warmup_epochs, int) or self.warmup_epochs < 0:
            raise ValueError("warmup_epochs must be a non-negative integer")
        if not isinstance(self.early_stopping_patience, int) or self.early_stopping_patience < 1:
            raise ValueError("early_stopping_patience must be a positive integer")
        if not isinstance(self.num_workers, int) or self.num_workers < 0:
            raise ValueError("num_workers must be a non-negative integer")
        if not isinstance(self.log_every, int) or self.log_every < 0:
            raise ValueError("log_every must be a non-negative integer")
        if not isinstance(self.device, str) or not self.device:
            raise ValueError("device must be a non-empty string")
        if not isinstance(self.checkpoint_name, str) or not self.checkpoint_name:
            raise ValueError("checkpoint_name must be a non-empty string")


def load_train_config(path=None, overrides=None) -> TrainConfig:
    cfg = TrainConfig()
    if path:
        if yaml is None:
            raise ImportError("PyYAML is required to read a configuration file")
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        if not isinstance(data, dict):
            raise ValueError("training configuration must be a YAML mapping")
        known = {field.name for field in fields(TrainConfig)}
        unknown = sorted(set(data) - known)
        if unknown:
            raise ValueError("unknown training configuration keys: {}".format(unknown))
        for key, value in data.items():
            setattr(cfg, key, value)
    for key, value in (overrides or {}).items():
        if key not in {field.name for field in fields(TrainConfig)}:
            raise ValueError("unknown training configuration key: {}".format(key))
        setattr(cfg, key, value)
    cfg.validate()
    return cfg


def config_dict(cfg: TrainConfig) -> Dict[str, Any]:
    return asdict(cfg)
