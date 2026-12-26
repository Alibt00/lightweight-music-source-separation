"""Input representations of the separator."""
from abc import ABC, abstractmethod

from torch import Tensor, nn


class BaseExtractor(nn.Module, ABC):
    """Convert audio to model input and back."""

    @abstractmethod
    def transform(self, wave: Tensor) -> Tensor:
        """Convert audio [B,C,T] to features."""

    @abstractmethod
    def inverse(self, features: Tensor, length: int) -> Tensor:
        """Convert features back to audio of the given length."""


class WaveformExtractor(BaseExtractor):
    """Use the raw waveform."""

    def transform(self, wave: Tensor) -> Tensor:
        """Return the waveform itself."""
        return wave

    def inverse(self, features: Tensor, length: int) -> Tensor:
        """Trim to the original length."""
        return features[..., :length]


class STFTExtractor(BaseExtractor):
    """Use the complex spectrogram."""

    def __init__(self, n_fft: int, hop_length: int) -> None:
        """Keep the STFT settings."""
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length

    def transform(self, wave: Tensor) -> Tensor:
        """Compute the STFT [B,C,F,K]."""
        raise NotImplementedError("STFT is not implemented yet")

    def inverse(self, features: Tensor, length: int) -> Tensor:
        """Compute the inverse STFT."""
        raise NotImplementedError("Inverse STFT is not implemented yet")
