"""Tables, figures and video for one processed recording."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import PipelineConfig

COLUMNS = [
    "id", "x_px", "y_px", "region_px", "extent", "bind_frame", "step_height", "peak_step",
    "step_quality", "z_max", "z_mean", "r_squared", "confidence",
]  # fmt: skip


def write_tables(name, events, noise, frames, config: PipelineConfig, output: Path) -> dict:
    table = pd.DataFrame(events, columns=COLUMNS)
    table.round(4).to_csv(output / "events.csv", index=False)
    confidence = table["confidence"]
    high = confidence > config.high_confidence
    medium = (confidence >= config.medium_confidence) & ~high

    def mean(column):
        return float(table[column].mean()) if len(table) else None

    summary = {
        "dataset": name,
        "method": "multi-scale step response with local z-score threshold",
        "frames": frames,
        "events": len(table),
        "high_confidence": int(high.sum()),
        "medium_confidence": int(medium.sum()),
        "low_confidence": int(len(table) - high.sum() - medium.sum()),
        "events_with_non_positive_step": int((table["step_height"] <= 0).sum()),
        "mean_confidence": mean("confidence"),
        "mean_step_height": mean("step_height"),
        "mean_peak_step": mean("peak_step"),
        "noise": noise,
        "config": asdict(config),
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def _save(fig, path: Path) -> None:
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _colour(confidence: float, config: PipelineConfig) -> str:
    if confidence > config.high_confidence:
        return "lime"
    return "yellow" if confidence >= config.medium_confidence else "red"


def _mark(ax, events, config):
    for e in events:
        radius = max(4, e["region_px"] ** 0.5 + 2)
        colour = _colour(e["confidence"], config)
        ax.add_patch(plt.Circle((e["x_px"], e["y_px"]), radius, fill=False, ec=colour, lw=0.8))


def plot_detection_map(name, stack, maps, events, config, output: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), layout="constrained")
    last = stack[-1]
    axes[0, 0].imshow(last, cmap="gray", vmin=np.percentile(last, 2), vmax=np.percentile(last, 98))
    _mark(axes[0, 0], events, config)
    axes[0, 0].set_title(
        f"Last frame, {len(events)} events (green high, yellow medium, red low confidence)"
    )
    panels = [
        (axes[0, 1], maps.z_score, "Local z-score"),
        (axes[1, 0], maps.height, "Largest step (counts)"),
    ]
    for ax, image, title in panels:
        shown = ax.imshow(image, cmap="viridis", vmin=0, vmax=np.percentile(image, 99.8))
        fig.colorbar(shown, ax=ax, shrink=0.7)
        ax.set_title(title)
    axes[1, 1].hist([e["confidence"] for e in events], bins=np.linspace(0, 1, 31), color="#4477aa")
    axes[1, 1].axvline(config.high_confidence, color="k", ls="--", label="high-confidence limit")
    axes[1, 1].set(xlabel="Confidence", ylabel="Events", title="Confidence distribution")
    axes[1, 1].legend()
    fig.suptitle(name)
    _save(fig, output / "detection_map.png")


def plot_kinetics(name, events, frames, config, output: Path) -> None:
    bind = np.array([e["bind_frame"] for e in events])
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), layout="constrained")
    axes[0].step(np.sort(bind), np.arange(1, len(bind) + 1), where="post", color="#4477aa")
    axes[0].set(xlabel="Frame", ylabel="Cumulative events", xlim=(0, frames))
    axes[1].hist(bind, bins=min(30, max(1, frames // 5)), range=(0, frames), color="#4477aa")
    axes[1].set(xlabel="Frame", ylabel="Events per bin")
    points = axes[2].scatter(
        bind, [e["peak_step"] for e in events], c=[e["confidence"] for e in events],
        cmap="viridis", vmin=0, vmax=1, s=14,
    )  # fmt: skip
    fig.colorbar(points, ax=axes[2], label="Confidence")
    axes[2].set(xlabel="Binding frame", ylabel="Peak step (counts)")
    fig.suptitle(name)
    _save(fig, output / "binding_kinetics.png")


def plot_traces(name, events, traces, output: Path, top: int = 12) -> None:
    if not events:
        return
    count = min(top, len(events))
    rows = (count + 3) // 4
    fig, axes = plt.subplots(
        rows, 4, figsize=(16, 2.8 * rows), layout="constrained", squeeze=False
    )
    for ax, event, trace in zip(axes.flat, events, traces):
        t, bind = np.arange(len(trace)), event["bind_frame"]
        ax.plot(t, trace, color="#4477aa", lw=0.9)
        ax.plot(t, np.where(t < bind, trace[:bind].mean(), trace[bind:].mean()), "r--", lw=1)
        title = f"#{event['id']}  C={event['confidence']:.2f}  R²={event['r_squared']:.2f}"
        ax.set_title(title, fontsize=9)
    for ax in axes.flat[count:]:
        ax.set_visible(False)
    fig.supxlabel("Frame")
    fig.supylabel("Filtered signal (counts)")
    fig.suptitle(f"{name}: highest-confidence events and fitted steps")
    _save(fig, output / "step_responses.png")


def write_video(stack, filtered, events, config, path: Path, fps: int = 10) -> None:
    """Raw frames with detections, next to the filtered frames."""
    import cv2

    _, h, w = stack.shape
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (2 * w, h))
    if not writer.isOpened():
        raise RuntimeError(f"could not open {path} for writing")
    low, high = np.percentile(stack[:: max(1, len(stack) // 20)], [1, 99])
    limit = np.percentile(np.abs(filtered[:: max(1, len(filtered) // 20)]), 99.5)
    bgr = {"lime": (0, 255, 0), "yellow": (0, 255, 255), "red": (0, 0, 255)}

    def grey(image, lo, hi):
        scaled = np.clip((image.astype(np.float32) - lo) / (hi - lo + 1e-9), 0, 1) * 255
        return cv2.cvtColor(scaled.astype(np.uint8), cv2.COLOR_GRAY2BGR)

    try:
        for t in range(len(stack)):
            left = grey(stack[t], low, high)
            for e in events:
                if e["bind_frame"] <= t:
                    centre = (round(e["x_px"]), round(e["y_px"]))
                    radius = max(4, int(e["region_px"] ** 0.5) + 2)
                    cv2.circle(left, centre, radius, bgr[_colour(e["confidence"], config)], 1)
            writer.write(np.hstack([left, grey(filtered[t], -limit, limit)]))
    finally:
        writer.release()
