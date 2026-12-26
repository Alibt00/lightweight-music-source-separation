"""Audio preprocessing."""
from torch import Tensor


def preprocess(mix: Tensor, targets: Tensor) -> tuple[Tensor, Tensor]:
    """Cut and normalize a song. Returns the input unchanged for now."""
    # : use the same window and the same gain for mix and targets
    return mix, targets
