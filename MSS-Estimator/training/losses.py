"""Training loss."""
from torch import Tensor
from torch.nn.functional import l1_loss


def separation_loss(estimates: Tensor, targets: Tensor) -> Tensor:
    """Compare the estimates with the true sources."""
    return l1_loss(estimates, targets)
