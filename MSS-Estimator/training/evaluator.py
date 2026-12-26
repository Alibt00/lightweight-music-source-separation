"""Evaluation."""
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader


def sdr(estimates: Tensor, targets: Tensor) -> Tensor:
    """Return the SDR of each sample in the batch. Returns NaN for now."""
    return torch.full((len(estimates),), float("nan"))


class Evaluator:
    """Score a separator on a dataset."""

    def __init__(self, separator: nn.Module) -> None:
        """Keep the separator."""
        self.separator = separator

    @torch.no_grad()
    def evaluate(self, loader: DataLoader) -> dict[str, float]:
        """Return the mean score over all samples."""
        self.separator.eval()
        scores = [sdr(self.separator(mix), targets) for mix, targets in loader]
        return {"SDR": torch.cat(scores).mean().item()}
