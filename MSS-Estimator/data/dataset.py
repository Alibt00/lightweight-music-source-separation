"""Datasets. Each item is a mixture [C,T] and its sources [S,C,T]."""
import torch
from torch import Tensor
from torch.utils.data import Dataset

from data.preprocessing import preprocess
from utils.config import Config


class DummyDataset(Dataset):
    """Silent audio for testing the pipeline."""

    def __init__(self, cfg: Config, split: str) -> None:
        """Keep the settings and the split name."""
        self.cfg = cfg
        self.split = split

    def __len__(self) -> int:
        """Return the number of samples."""
        return 4

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        """Return one silent sample."""
        mix = torch.zeros(self.cfg.channels, self.cfg.segment_samples)
        targets = torch.zeros(len(self.cfg.targets), *mix.shape)
        return preprocess(mix, targets)


class MUSDBDataset(Dataset):
    """Songs from MUSDB18."""

    def __init__(self, cfg: Config, split: str) -> None:
        """Keep the settings and the split name."""
        self.cfg = cfg
        self.split = split

    def __len__(self) -> int:
        """Return the number of songs."""
        raise NotImplementedError("MUSDB18 is not implemented yet")

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        """Load and preprocess one song."""
        raise NotImplementedError("MUSDB18 is not implemented yet")
