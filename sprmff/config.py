"""Settings of the step-response detection pipeline."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PipelineConfig:
    """Defaults are the values given in the paper's implementation details."""

    # Background and drift
    background_frames: int = 5
    drift_order: int = 2
    highpass_sigma: float = 50.0
    temporal_smoothing: int = 3

    # Step detection. A scale of 1.0 or less means "no spatial smoothing".
    step_window: int = 7
    scales: tuple[float, ...] = (1.0, 1.5, 2.0)
    local_sigma: float = 30.0
    z_threshold: float = 3.0
    # Absolute, in camera counts: retune it for a camera with another bit depth.
    min_step_height: float = 40.0
    edge_margin: int = 5

    # Region filtering
    min_region_px: int = 3
    max_region_px: int = 300
    min_extent: float = 0.1
    # Optional stricter filter. None reproduces the counts in the paper, which
    # include regions whose whole-record step is weak or negative.
    min_step_quality: float | None = None
    # Optional: keep only the most confident of several events that lie within
    # this distance and bind within ``merge_frames`` of each other. Diffraction
    # fringes can make one particle appear as several events.
    merge_distance_px: float | None = None
    merge_frames: int = 3

    # Confidence classes used in the reports
    high_confidence: float = 0.3
    medium_confidence: float = 0.1

    def __post_init__(self) -> None:
        if self.step_window < 1 or self.background_frames < 1 or self.temporal_smoothing < 1:
            raise ValueError("step_window, background_frames and temporal_smoothing must be >= 1")
        if not self.scales:
            raise ValueError("at least one scale is required")
        if self.min_region_px > self.max_region_px:
            raise ValueError("min_region_px is larger than max_region_px")
        if self.edge_margin < 0:
            raise ValueError("edge_margin must be >= 0")
