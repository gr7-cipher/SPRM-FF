"""Multi-scale step-response detection of binding events."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import find_objects, gaussian_filter, label

from .config import PipelineConfig
from .preprocessing import parallel_frames


@dataclass
class StepMaps:
    """Per-pixel results of the step search."""

    height: np.ndarray  # largest step over time and scale
    frame: np.ndarray  # frame at which that step occurs
    z_score: np.ndarray  # height standardised by its local neighbourhood
    mask: np.ndarray  # pixels passing both thresholds


def step_maps(filtered: np.ndarray, config: PipelineConfig) -> StepMaps:
    """Find the largest upward step of every pixel.

    The score at frame t is the mean of frames [t, t + w) minus the mean of
    [t - w, t). Window sums are updated frame by frame, so the full score volume
    is never held in memory.
    """
    n, h, w_px = filtered.shape
    w = config.step_window
    if n <= 2 * w:
        raise ValueError(f"need more than {2 * w} frames for step_window={w}, got {n}")

    height = np.zeros((h, w_px))
    frame = np.zeros((h, w_px), dtype=np.int32)
    buffer = np.empty_like(filtered) if max(config.scales) > 1.0 else None
    for scale in config.scales:
        if scale > 1.0:

            def smooth(t: int, sigma: float = scale) -> None:
                gaussian_filter(filtered[t], sigma, output=buffer[t])

            parallel_frames(smooth, n)
            data = buffer
        else:
            data = filtered

        before = data[:w].sum(axis=0, dtype=np.float64)
        after = data[w : 2 * w].sum(axis=0, dtype=np.float64)
        for t in range(w, n - w):
            score = (after - before) / w
            better = score > height
            height[better] = score[better]
            frame[better] = t
            leaving = data[t].astype(np.float64)
            before += leaving - data[t - w]
            after += data[t + w] - leaving

    local_mean = gaussian_filter(height, config.local_sigma)
    local_std = np.sqrt(gaussian_filter((height - local_mean) ** 2, config.local_sigma) + 1e-10)
    z_score = (height - local_mean) / (local_std + 1e-6)

    mask = (z_score > config.z_threshold) & (height > config.min_step_height)
    m = config.edge_margin
    if m:
        mask[:m], mask[-m:], mask[:, :m], mask[:, -m:] = False, False, False, False
    return StepMaps(height, frame, z_score, mask)


def _merge_neighbours(found, config: PipelineConfig) -> list:
    """Drop events close in space and time to a more confident one (list is sorted)."""
    kept: list = []
    for event, trace in found:
        duplicate = any(
            np.hypot(event["x_px"] - k["x_px"], event["y_px"] - k["y_px"])
            <= config.merge_distance_px
            and abs(event["bind_frame"] - k["bind_frame"]) <= config.merge_frames
            for k, _ in kept
        )
        if not duplicate:
            kept.append((event, trace))
    return kept


def characterize(
    filtered: np.ndarray, maps: StepMaps, config: PipelineConfig
) -> tuple[list[dict], list[np.ndarray]]:
    """Measure each connected region of the mask.

    Returns the events, sorted by falling confidence, and their time traces.
    """
    n = len(filtered)
    labels, _ = label(maps.mask)
    found = []
    for index, box in enumerate(find_objects(labels), start=1):
        region = labels[box] == index
        size = int(region.sum())
        if not config.min_region_px <= size <= config.max_region_px:
            continue
        extent = size / region.size  # filled fraction of the bounding box
        if extent < config.min_extent:
            continue

        trace = filtered[(slice(None), *box)][:, region].mean(axis=1, dtype=np.float64)
        bind = int(round(maps.frame[box][region].mean()))
        bind = max(1, min(bind, n - 1))
        before, after = trace[:bind].mean(), trace[bind:].mean()
        step = after - before
        quality = step / (trace.std() + 1e-6)
        if config.min_step_quality is not None and quality < config.min_step_quality:
            continue

        z = maps.z_score[box][region]
        fit = np.where(np.arange(n) < bind, before, after)
        r_squared = 1 - ((trace - fit) ** 2).sum() / (((trace - trace.mean()) ** 2).sum() + 1e-10)
        confidence = (z.mean() / 10) * (quality / 3) * min(1.0, size / 5)

        ys, xs = np.nonzero(region)
        found.append((
            {
                "x_px": float(xs.mean() + box[1].start),
                "y_px": float(ys.mean() + box[0].start),
                "region_px": size,
                "extent": float(extent),
                "bind_frame": bind,
                # Difference of the means over the whole record before and after binding
                "step_height": float(step),
                # Mean over the region of the largest windowed step
                "peak_step": float(maps.height[box][region].mean()),
                "step_quality": float(quality),
                "z_max": float(z.max()),
                "z_mean": float(z.mean()),
                "r_squared": float(r_squared),
                "confidence": float(np.clip(confidence, 0.0, 1.0)),
            },
            trace,
        ))
    found.sort(key=lambda item: -item[0]["confidence"])
    if config.merge_distance_px is not None:
        found = _merge_neighbours(found, config)
    events = [{"id": i, **event} for i, (event, _) in enumerate(found, start=1)]
    return events, [trace for _, trace in found]


def detect(
    filtered: np.ndarray, config: PipelineConfig
) -> tuple[list[dict], list[np.ndarray], StepMaps]:
    maps = step_maps(filtered, config)
    events, traces = characterize(filtered, maps, config)
    return events, traces, maps
