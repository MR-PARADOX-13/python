"""Motion-outlier rejection using the paper's two-standard-deviation criterion.

Paper: Wang et al., IEEE IoT 2024. Measurements captured during excessive
subject/camera motion are unreliable and are rejected. The criterion:

    reject if motion_intensity > mean(history) + k * std(history)   (k = 2)

This module maintains a rolling window of per-frame motion intensities and
decides whether the current frame's measurement should be rejected.

Rejected estimates are PRESERVED (not discarded) for research debugging, per
the spec: "Preserve rejected estimates for debugging. Never silently replace
invalid measurements with normal values."
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class MotionRejectionResult:
    """Outcome of a motion-rejection check for one frame/measurement."""
    rejected: bool
    motion_intensity: float
    mean_motion: float
    std_motion: float
    threshold: float
    reason: Optional[str] = None
    raw_value_preserved: Optional[float] = None   # debugging: the rejected value


@dataclass
class MotionRejectionStats:
    """Running statistics over a session."""
    total_checks: int = 0
    total_rejected: int = 0
    rejected_values: list[float] = field(default_factory=list)

    @property
    def rejection_rate(self) -> float:
        return self.total_rejected / self.total_checks if self.total_checks else 0.0


class MotionRejector:
    """Two-standard-deviation motion-outlier rejector.

    Parameters
    ----------
    window_size:
        Number of recent frames used to estimate motion mean/std.
    k_sigma:
        Standard-deviation multiplier. Paper: 2.0.
    warmup_frames:
        Frames collected before rejection activates (need stable baseline).
    min_std:
        Floor on std to avoid rejecting on tiny fluctuations when motion is
        near-constant (prevents divide-by-near-zero hypersensitivity).
    """

    def __init__(
        self,
        window_size: int = 150,
        k_sigma: float = 2.0,
        warmup_frames: int = 30,
        min_std: float = 1e-3,
    ):
        self.window_size = window_size
        self.k_sigma = k_sigma
        self.warmup_frames = warmup_frames
        self.min_std = min_std
        self._history: deque[float] = deque(maxlen=window_size)
        self.stats = MotionRejectionStats()

    def check(
        self,
        motion_intensity: float,
        measurement_value: Optional[float] = None,
    ) -> MotionRejectionResult:
        """Check whether the current measurement should be rejected.

        Parameters
        ----------
        motion_intensity:
            Current frame's motion magnitude (e.g. from
            MotionExtractor.frame_motion_intensity() or MotionResult.motion_magnitude).
        measurement_value:
            The vital-sign value associated with this frame (preserved if rejected).

        Returns
        -------
        MotionRejectionResult. During warm-up, never rejects (baseline unstable).
        """
        self.stats.total_checks += 1

        # Compute stats BEFORE adding the current sample so a spike is judged
        # against the established baseline, not against itself.
        if len(self._history) < self.warmup_frames:
            self._history.append(float(motion_intensity))
            return MotionRejectionResult(
                rejected=False,
                motion_intensity=float(motion_intensity),
                mean_motion=0.0,
                std_motion=0.0,
                threshold=float("inf"),
                reason="warmup",
            )

        arr = np.array(self._history, dtype=float)
        mean = float(np.mean(arr))
        std = max(float(np.std(arr)), self.min_std)
        threshold = mean + self.k_sigma * std

        rejected = motion_intensity > threshold

        result = MotionRejectionResult(
            rejected=rejected,
            motion_intensity=float(motion_intensity),
            mean_motion=mean,
            std_motion=std,
            threshold=threshold,
            reason="Excessive motion" if rejected else None,
            raw_value_preserved=measurement_value if rejected else None,
        )

        if rejected:
            self.stats.total_rejected += 1
            if measurement_value is not None:
                self.stats.rejected_values.append(float(measurement_value))
        else:
            # Only non-rejected frames update the baseline, so a transient
            # motion burst does not inflate the threshold and mask later bursts.
            self._history.append(float(motion_intensity))

        return result

    def reset(self) -> None:
        self._history.clear()
        self.stats = MotionRejectionStats()
