"""U-Net (Ronneberger et al., 2015) with padded convolutions and batch normalisation."""

import torch
from torch import nn


def conv_block(inputs: int, outputs: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, padding=1, bias=False),
        nn.BatchNorm2d(outputs),
        nn.ReLU(inplace=True),
        nn.Conv2d(outputs, outputs, 3, padding=1, bias=False),
        nn.BatchNorm2d(outputs),
        nn.ReLU(inplace=True),
    )


class UNet(nn.Module):
    """Return one logit per pixel. Height and width must be divisible by 2 ** depth.

    With `skip=False` the decoder no longer sees the encoder features. Everything else is unchanged,
    which makes it a fair way to measure what the skip connections contribute.
    """

    def __init__(self, width: int = 32, depth: int = 4, skip: bool = True, dropout: float = 0.3):
        super().__init__()
        self.skip = skip
        widths = [width * 2**level for level in range(depth + 1)]

        self.encoder = nn.ModuleList(
            conv_block(1 if level == 0 else widths[level - 1], widths[level]) for level in range(depth)
        )
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = conv_block(widths[-2], widths[-1])
        self.dropout = nn.Dropout2d(dropout)
        self.up = nn.ModuleList(
            nn.ConvTranspose2d(widths[level + 1], widths[level], 2, stride=2) for level in reversed(range(depth))
        )
        self.decoder = nn.ModuleList(
            conv_block(widths[level] * (2 if skip else 1), widths[level]) for level in reversed(range(depth))
        )
        self.head = nn.Conv2d(width, 1, 1)  # logits: no activation here

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = []
        for block in self.encoder:
            x = block(x)
            features.append(x)
            x = self.pool(x)
        x = self.dropout(self.bottleneck(x))
        for up, block, feature in zip(self.up, self.decoder, reversed(features)):
            x = up(x)
            x = block(torch.cat([feature, x], dim=1) if self.skip else x)
        return self.head(x)


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


@torch.no_grad()
def predict(model: nn.Module, x: torch.Tensor, flips: bool = True) -> torch.Tensor:
    """Membrane probability, averaged over the 8 flips and rotations of each slice when `flips` is set."""
    model.eval()
    if not flips:
        return torch.sigmoid(model(x))
    total = torch.zeros_like(x)
    for turns in range(4):
        for mirror in (False, True):
            view = torch.rot90(x.flip(-1) if mirror else x, turns, (-2, -1))
            out = torch.rot90(torch.sigmoid(model(view)), -turns, (-2, -1))
            total += out.flip(-1) if mirror else out
    return total / 8
