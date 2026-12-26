"""Training loop."""
from torch import Tensor, nn
from torch.utils.data import DataLoader

from training.evaluator import Evaluator
from training.losses import separation_loss


class Trainer:
    """Train a separator and validate it after each epoch."""

    def __init__(self, separator: nn.Module, train_loader: DataLoader, valid_loader: DataLoader,
                 evaluator: Evaluator) -> None:
        """Keep the parts needed for training."""
        self.separator = separator
        self.train_loader = train_loader
        self.valid_loader = valid_loader
        self.evaluator = evaluator

    def train_step(self, mix: Tensor, targets: Tensor) -> None:
        """Run one batch."""
        separation_loss(self.separator(mix), targets)
        # : backward pass and optimizer step

    def fit(self, epochs: int) -> None:
        """Train for the given number of epochs."""
        for epoch in range(epochs):
            self.separator.train()
            for mix, targets in self.train_loader:
                self.train_step(mix, targets)
            print(f"Epoch {epoch + 1}, validation:", self.evaluator.evaluate(self.valid_loader))
