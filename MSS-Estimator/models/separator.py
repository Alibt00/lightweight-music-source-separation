"""The complete separator."""
from torch import Tensor, nn

from models.estimator import Estimator
from models.features import BaseExtractor


class Separator(nn.Module):
    """Separate audio using a feature extractor, a network and an estimator."""

    def __init__(self, extractor: BaseExtractor, model: nn.Module, estimation: str = "mapping") -> None:
        """Set up the separation pipeline."""
        super().__init__()
        self.extractor = extractor
        self.model = model
        self.estimator = Estimator(estimation)

    def forward(self, mix: Tensor) -> Tensor:
        """Separate mixtures [B,C,T] into sources [B,S,C,T]."""
        features = self.extractor.transform(mix)
        predictions = self.model(features)
        estimates = self.estimator.estimate(predictions, features)
        return self.extractor.inverse(estimates, length=mix.size(-1))

    def separate(self, song: Tensor) -> Tensor:
        """Separate a full song chunk by chunk."""
        raise NotImplementedError("Full songs are not supported yet")
