"""Training and sliding-window inference for the networks."""

from __future__ import annotations

import copy

import numpy as np
import torch
from scipy.ndimage import find_objects, label
from torch import nn

from .model import focal_dice_loss

PATCH = (16, 64, 64)


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def normalize(filtered: np.ndarray) -> np.ndarray:
    """Scale a preprocessed recording by a robust estimate of its spread."""
    median = np.median(filtered)
    mad = np.median(np.abs(filtered - median))
    return ((filtered - median) / (1.4826 * mad + 1e-6)).astype(np.float32)


def sample_patch(volume, labels, events, rng, patch=PATCH, event_fraction=0.7):
    """Cut a patch, centred near a binding event with probability ``event_fraction``."""
    limits = [s - p for s, p in zip(volume.shape, patch)]
    if min(limits) < 0:
        raise ValueError(f"recording {volume.shape} is smaller than the patch {patch}")
    if events and rng.random() < event_fraction:
        event = events[rng.integers(len(events))]
        # The jitter in time also serves as the time-shift augmentation.
        start = [
            int(np.clip(c - p // 2 + rng.integers(-p // 4, p // 4 + 1), 0, limit))
            for c, p, limit in zip(event, patch, limits)
        ]
    else:
        start = [int(rng.integers(limit + 1)) for limit in limits]
    box = tuple(slice(s, s + p) for s, p in zip(start, patch))
    return volume[box], labels[box]


def augment(x, y, rng, noise_std=0.1):
    """Rotation and reflection in the image plane, plus a little noise."""
    k = int(rng.integers(4))
    x, y = np.rot90(x, k, (1, 2)), np.rot90(y, k, (1, 2))
    if rng.random() < 0.5:
        x, y = x[:, :, ::-1], y[:, :, ::-1]
    return x + rng.normal(0, noise_std, x.shape), y


def train(
    model: nn.Module,
    recordings,
    validate,
    *,
    steps: int,
    batch_size: int = 4,
    lr: float = 1e-3,
    checks: int = 5,
    seed: int = 0,
    device: torch.device | str = "cpu",
):
    """Train on ``(volume, labels, events)`` tuples and keep the best weights.

    ``validate(model)`` returns a score for which higher is better. It must use
    recordings that are neither trained on nor reported as test results.
    """
    rng = np.random.default_rng(seed)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=lr, total_steps=steps)
    every = max(1, steps // checks)
    best_score, best_state, history = -np.inf, None, []
    running = []
    for step in range(1, steps + 1):
        model.train()
        pairs = [
            augment(*sample_patch(*recordings[rng.integers(len(recordings))], rng), rng)
            for _ in range(batch_size)
        ]
        x = torch.tensor(np.stack([p[0] for p in pairs])[:, None], dtype=torch.float32)
        y = torch.tensor(np.stack([p[1] for p in pairs])[:, None].copy(), dtype=torch.float32)
        loss = focal_dice_loss(model(x.to(device)), y.to(device))
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        schedule.step()
        running.append(loss.item())
        if step % every == 0 or step == steps:
            score = float(validate(model))
            history.append({"step": step, "loss": float(np.mean(running)), "score": score})
            print(f"  step {step}/{steps}  loss {history[-1]['loss']:.4f}  val {score:.3f}")
            running = []
            if score > best_score:
                best_score, best_state = score, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return history


def _starts(length: int, window: int) -> list[int]:
    if length < window:
        raise ValueError(f"dimension {length} is smaller than the window {window}")
    starts = list(range(0, length - window + 1, max(1, window // 2)))
    if starts[-1] != length - window:
        starts.append(length - window)
    return starts


@torch.no_grad()
def predict(model: nn.Module, volume: np.ndarray, device="cpu", patch=PATCH) -> np.ndarray:
    """Probability volume, averaged over half-overlapping windows."""
    model.eval()
    total = np.zeros(volume.shape, dtype=np.float32)
    count = np.zeros(volume.shape, dtype=np.float32)
    for t in _starts(volume.shape[0], patch[0]):
        for y in _starts(volume.shape[1], patch[1]):
            for x in _starts(volume.shape[2], patch[2]):
                box = tuple(slice(s, s + p) for s, p in zip((t, y, x), patch))
                batch = torch.from_numpy(volume[box][None, None].copy()).to(device)
                total[box] += torch.sigmoid(model(batch))[0, 0].float().cpu().numpy()
                count[box] += 1
    return total / count


def events_from_probability(
    probability: np.ndarray, threshold: float, min_frames: int = 4, min_pixels: int = 3
) -> list[tuple[float, float, float]]:
    """Turn a probability volume into ``(frame, y, x)`` events.

    Binding is permanent, so a pixel counts as bound when it stays above the
    threshold for at least ``min_frames`` frames.
    """
    bound = probability > threshold
    persistent = bound.sum(axis=0) >= min_frames
    labels, _ = label(persistent)
    events = []
    for index, box in enumerate(find_objects(labels), start=1):
        region = labels[box] == index
        if region.sum() < min_pixels:
            continue
        ys, xs = np.nonzero(region)
        trace = probability[(slice(None), *box)][:, region].mean(axis=1)
        # The binding frame is the split that best separates low from high values.
        n = len(trace)
        gains = [trace[t:].mean() - trace[:t].mean() for t in range(1, n)]
        frame = int(np.argmax(gains)) + 1
        events.append((frame, float(ys.mean() + box[0].start), float(xs.mean() + box[1].start)))
    return events
