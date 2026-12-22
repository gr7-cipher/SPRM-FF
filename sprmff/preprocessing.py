"""Background subtraction, drift correction and noise statistics."""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.ndimage import gaussian_filter, uniform_filter1d

from .config import PipelineConfig


def parallel_frames(function, count: int) -> None:
    """Run ``function(i)`` for each frame. SciPy's filters release the GIL."""
    with ThreadPoolExecutor(max_workers=os.cpu_count()) as pool:
        for _ in pool.map(function, range(count)):
            pass


def estimate_drift(stack: np.ndarray, order: int) -> np.ndarray:
    """Polynomial fit to the mean intensity of each frame, relative to frame 0."""
    means = np.array([frame.mean(dtype=np.float64) for frame in stack])
    t = np.arange(len(stack))
    curve = np.polyval(np.polyfit(t, means, min(order, len(stack) - 1)), t)
    return (curve - curve[0]).astype(np.float32)


def preprocess(stack: np.ndarray, config: PipelineConfig) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(filtered, drift)``; the input is left unchanged.

    1. subtract the global drift, fitted as a polynomial in time;
    2. subtract the per-pixel median of the first ``background_frames`` frames;
    3. subtract a wide Gaussian blur of each frame (spatial high-pass);
    4. smooth in time with a short uniform filter.
    """
    if stack.ndim != 3:
        raise ValueError(f"expected (frames, height, width), got shape {stack.shape}")
    drift = estimate_drift(stack, config.drift_order)
    n = min(config.background_frames, len(stack))
    background = np.median(stack[:n].astype(np.float32) - drift[:n, None, None], axis=0)

    filtered = np.empty(stack.shape, dtype=np.float32)

    def process(t: int) -> None:
        difference = stack[t].astype(np.float32) - drift[t] - background
        filtered[t] = difference - gaussian_filter(difference, config.highpass_sigma)

    parallel_frames(process, len(stack))
    uniform_filter1d(filtered, size=config.temporal_smoothing, axis=0, output=filtered)
    return filtered, drift


def noise_statistics(stack: np.ndarray, filtered: np.ndarray, drift: np.ndarray) -> dict:
    """Noise summary of a recording.

    ``snr_db`` is a variance ratio averaged over the whole field: the temporal
    variance of the filtered signal over half the variance of frame-to-frame
    differences. It is not the contrast-to-noise ratio of single particles.
    """
    if len(stack) < 2:
        raise ValueError("noise statistics need at least two frames")
    shape = stack.shape[1:]
    total, total_sq = np.zeros(shape), np.zeros(shape)
    absolute = 0.0
    previous = stack[0].astype(np.float64) - drift[0]
    for t in range(1, len(stack)):
        current = stack[t].astype(np.float64) - drift[t]
        difference = current - previous
        total += difference
        total_sq += difference**2
        absolute += np.abs(difference).mean()
        previous = current
    n = len(stack) - 1
    noise_power = (total_sq / n - (total / n) ** 2).mean() / 2

    mean = filtered.mean(axis=0, dtype=np.float64)
    square = np.zeros(shape)
    for frame in filtered:
        square += (frame - mean) ** 2
    variance = square / len(filtered)

    return {
        "temporal_noise_std": float(np.sqrt(total_sq.mean() / n - (total.mean() / n) ** 2)),
        "temporal_noise_mean_abs": float(absolute / n),
        "filtered_std_mean": float(np.sqrt(variance).mean()),
        "snr_db": float(10 * np.log10((variance.mean() + 1e-12) / (noise_power + 1e-12))),
        "mean_intensity": float(stack.mean(dtype=np.float64)),
        "min_intensity": float(stack.min()),
        "max_intensity": float(stack.max()),
    }
