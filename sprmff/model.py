"""3D residual U-Net with dual-attention gates on the skip connections."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class SqueezeExcitation3D(nn.Module):
    """Channel attention from globally pooled features."""

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        hidden = max(4, channels // reduction)
        self.fc = nn.Sequential(
            nn.Linear(channels, hidden), nn.ReLU(inplace=True), nn.Linear(hidden, channels)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weights = torch.sigmoid(self.fc(x.mean(dim=(2, 3, 4))))
        return x * weights[:, :, None, None, None]


class SelfAttention3D(nn.Module):
    """Self-attention in which every voxel queries a pooled set of keys and values.

    Full voxel-to-voxel attention needs memory quadratic in the volume (about
    17 GB for one 16 x 64 x 64 patch). Pooling the keys and values to at most
    ``pool`` positions keeps the global context at linear cost.
    """

    def __init__(self, channels: int, pool: tuple[int, int, int] = (4, 8, 8)):
        super().__init__()
        hidden = max(4, channels // 8)
        self.pool = pool
        self.query = nn.Conv3d(channels, hidden, 1)
        self.key = nn.Conv3d(channels, hidden, 1)
        self.value = nn.Conv3d(channels, channels, 1)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        size = [min(p, s) for p, s in zip(self.pool, x.shape[2:])]
        # Every size here is a power of two, so plain average pooling is exact.
        kernel = [s // p for s, p in zip(x.shape[2:], size)]
        context = F.avg_pool3d(x, kernel, kernel) if max(kernel) > 1 else x
        q = self.query(x).flatten(2).transpose(1, 2)
        k = self.key(context).flatten(2).transpose(1, 2)
        v = self.value(context).flatten(2).transpose(1, 2)
        weights = torch.softmax(q @ k.transpose(1, 2) / q.shape[-1] ** 0.5, dim=-1)
        out = (weights @ v).transpose(1, 2).reshape(x.shape)
        return x + self.gamma * out


class DualAttentionGate3D(nn.Module):
    """Filter skip features by channel, then spatial, attention."""

    def __init__(self, channels: int):
        super().__init__()
        self.channel = SqueezeExcitation3D(channels)
        self.spatial = SelfAttention3D(channels)
        self.project = nn.Sequential(
            nn.Conv3d(channels, channels, 1, bias=False),
            nn.BatchNorm3d(channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, skip: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        return self.project(self.spatial(self.channel(skip + gate)))


class ResidualBlock3D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm3d(out_channels),
        )
        self.shortcut = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Sequential(
                nn.Conv3d(in_channels, out_channels, 1, bias=False), nn.BatchNorm3d(out_channels)
            )
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.body(x) + self.shortcut(x))


class ResUNet3D(nn.Module):
    """Input and output have shape (batch, 1, frames, height, width).

    The output is a logit. The default widths are the 32 to 512 channels given in
    the paper. Each input dimension must be divisible by ``self.stride``.
    """

    def __init__(self, base: int = 32, levels: int = 5):
        super().__init__()
        if levels < 2:
            raise ValueError("levels must be at least 2")
        widths = [base * 2**i for i in range(levels)]
        self.stride = 2 ** (levels - 1)
        self.encoders = nn.ModuleList(
            ResidualBlock3D(i, o) for i, o in zip([1, *widths[:-1]], widths)
        )
        pairs = list(zip(widths[:0:-1], widths[-2::-1]))
        self.ups = nn.ModuleList(nn.ConvTranspose3d(i, o, 2, stride=2) for i, o in pairs)
        self.gates = nn.ModuleList(DualAttentionGate3D(o) for _, o in pairs)
        self.decoders = nn.ModuleList(ResidualBlock3D(2 * o, o) for _, o in pairs)
        self.head = nn.Conv3d(widths[0], 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if any(s % self.stride for s in x.shape[2:]):
            raise ValueError(f"input size {tuple(x.shape[2:])} is not divisible by {self.stride}")
        skips = []
        for i, encoder in enumerate(self.encoders):
            x = encoder(F.max_pool3d(x, 2) if i else x)
            skips.append(x)
        skips.pop()
        for up, gate, decoder in zip(self.ups, self.gates, self.decoders):
            x = up(x)
            x = decoder(torch.cat([gate(skips.pop(), x), x], dim=1))
        return self.head(x)


class FCN3D(nn.Module):
    """Plain fully convolutional baseline: no skips, residuals or attention."""

    stride = 1

    def __init__(self, base: int = 16, depth: int = 4):
        super().__init__()
        layers: list[nn.Module] = []
        channels = 1
        for _ in range(depth):
            layers += [
                nn.Conv3d(channels, base, 3, padding=1, bias=False),
                nn.BatchNorm3d(base),
                nn.ReLU(inplace=True),
            ]
            channels = base
        self.net = nn.Sequential(*layers, nn.Conv3d(base, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def focal_dice_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    focal_weight: float = 1.0,
    dice_weight: float = 1.0,
    alpha: float = 0.75,
    gamma: float = 2.0,
) -> torch.Tensor:
    """Weighted sum of focal loss and soft Dice loss."""
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    p = torch.sigmoid(logits)
    p_true = p * target + (1 - p) * (1 - target)
    balance = alpha * target + (1 - alpha) * (1 - target)
    focal = (balance * (1 - p_true) ** gamma * bce).mean()
    dice = 1 - (2 * (p * target).sum() + 1) / (p.sum() + target.sum() + 1)
    return focal_weight * focal + dice_weight * dice
