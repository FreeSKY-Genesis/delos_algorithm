"""Configuration for DELOS training.

Values stated in the manuscript are used where it states them: 32 pairs per
training batch (Sect. 2.2.2), contrastive temperature 0.07 (Sect. 2.2.5),
100 views per pair (Sect. 2.2.2), 4096 input bins (Sect. 2.1.3), a 2048-d
feature vector (Sect. 2.2.3) and 14 training epochs (Appendix A.2).  The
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

    # optimisation
    batch_size: int = 32               # pairs per batch (paper Sect. 2.2.2)
    epochs: int = 14                   # paper Appendix A.2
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


def load_train_config(path=None, overrides=None) -> TrainConfig:
    cfg = TrainConfig()
    if path:
        if yaml is None:
            raise ImportError("PyYAML is required to read a configuration file")
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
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
    return cfg


def config_dict(cfg: TrainConfig) -> Dict[str, Any]:
    return asdict(cfg)
