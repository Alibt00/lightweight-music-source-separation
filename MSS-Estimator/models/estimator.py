"""Interpret a network prediction as source features or masks."""
from torch import Tensor


class Estimator:
    """Convert predictions [B,S,C,...] to source features."""

    def __init__(self, mode: str = "mapping") -> None:
        if mode not in ("mapping", "masking"):
            raise ValueError("estimation must be 'mapping' or 'masking'")
        self.mode = mode

    def estimate(self, predictions: Tensor, features: Tensor) -> Tensor:
        """In masking mode the network must already output masks."""
        if self.mode == "mapping":
            return predictions
        # Share the same mixture across sources: [B,C,...] -> [B,1,C,...].
        return predictions * features.unsqueeze(1)
