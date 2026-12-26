"""Project settings."""
from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass
class Config:
    """The contents of config.yaml."""

    dataset: str
    data_root: str
    sample_rate: int
    channels: int
    segment_samples: int
    targets: list[str]
    representation: str
    n_fft: int
    hop_length: int
    batch_size: int
    epochs: int
    estimation: str = "mapping"


def load_config(path: Path) -> Config:
    """Read the settings from a YAML file."""
    cfg = Config(**yaml.safe_load(path.read_text(encoding="utf-8")))
    # A bare "vocals" would count as six targets, one per letter.
    if not isinstance(cfg.targets, list) or not cfg.targets or len(set(cfg.targets)) < len(cfg.targets):
        raise ValueError("targets must be a list of different names, for example [vocals]")
    return cfg
