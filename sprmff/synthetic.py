"""Synthetic recordings with known binding events.

The generator is a simple phenomenological model: a static uneven background,
slow drift, white noise, and particles that appear at one frame and stay. It is
meant for testing and for comparing methods, not as a simulation of the optics.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SyntheticConfig:
    frames: int = 32
    size: int = 128
    events: tuple[int, int] = (6, 12)  # inclusive range per recording
    # Central step height divided by the noise standard deviation of one pixel
    contrast: tuple[float, float] = (0.8, 2.0)
    core_sigma: tuple[float, float] = (1.2, 2.0)
    noise_std: float = 50.0
    edge_frames: int = 8  # no binding this close to either end
    margin: int = 10


def particle_pattern(core_sigma: float, radius: int = 12) -> np.ndarray:
    """Bright spot with weak, damped rings. The centre has value 1."""
    y, x = np.mgrid[-radius : radius + 1, -radius : radius + 1]
    r = np.hypot(x, y)
    rings = 0.15 * np.cos(2 * np.pi * r / (4 * core_sigma)) * np.exp(-r / (3 * core_sigma))
    return (np.exp(-(r**2) / (2 * core_sigma**2)) + rings) / 1.15


def generate(rng: np.random.Generator, config: SyntheticConfig = SyntheticConfig()):
    """Return ``(stack, labels, events)``.

    ``labels`` marks the core of each particle from its binding frame onwards.
    ``events`` is a list of ``(frame, y, x)``.
    """
    n, size = config.frames, config.size
    if n <= 2 * config.edge_frames or size <= 2 * config.margin:
        raise ValueError("recording is too short or too small for the chosen margins")
    y, x = np.mgrid[0:size, 0:size]
    phase = rng.uniform(0, 2 * np.pi, 2)
    background = 2000 + 300 * np.sin(2 * np.pi * x / size + phase[0]) * np.cos(
        2 * np.pi * y / size + phase[1]
    )
    drift = rng.normal(0, 40) * np.linspace(0, 1, n) + rng.normal(0, 20) * np.linspace(0, 1, n) ** 2
    stack = background + drift[:, None, None] + rng.normal(0, config.noise_std, (n, size, size))
    labels = np.zeros((n, size, size), dtype=np.uint8)

    events: list[tuple[int, int, int]] = []
    radius = 12
    for _ in range(rng.integers(config.events[0], config.events[1] + 1)):
        # Position and time are drawn once per particle; keep particles separable.
        for _ in range(100):
            cy, cx = rng.integers(config.margin, size - config.margin, 2)
            if all(np.hypot(cy - ey, cx - ex) > 10 for _, ey, ex in events):
                break
        else:
            continue
        bind = int(rng.integers(config.edge_frames, n - config.edge_frames))
        sigma = rng.uniform(*config.core_sigma)
        height = rng.uniform(*config.contrast) * config.noise_std
        y0, y1 = max(0, cy - radius), min(size, cy + radius + 1)
        x0, x1 = max(0, cx - radius), min(size, cx + radius + 1)
        pattern = particle_pattern(sigma, radius)[
            y0 - cy + radius : y1 - cy + radius, x0 - cx + radius : x1 - cx + radius
        ]
        stack[bind:, y0:y1, x0:x1] += height * pattern
        core = np.hypot(y - cy, x - cx) <= 1.5 * sigma
        labels[bind:, core] = 1
        events.append((bind, int(cy), int(cx)))
    return stack.astype(np.float32), labels, events
