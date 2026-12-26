"""The proposed network."""
from torch import Tensor, nn


class ProposedModel(nn.Module):
    """Lightweight separation network. The layers go here."""

    def __init__(self, n_sources: int) -> None:
        """Set the number of sources to predict."""
        super().__init__()
        self.n_sources = n_sources

    def forward(self, x: Tensor) -> Tensor:
        """Predict source features or masks [B,S,C,...]. Returns zeros for now."""
        return x.new_zeros(x.size(0), self.n_sources, *x.shape[1:])
