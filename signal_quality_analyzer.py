"""Signal quality analysis for camera-based vital signs.

Evaluates motion intensity and signal stability to reject low-quality
measurements, following the reference paper's motion-metric approach.
"""

from __future__ import annotations

import cv2
import numpy as np


class SignalQualityAnalyzer:
    """Computes signal quality from frame-to-frame motion and RGB variance."""

    def __init__(self, max_motion_intensity: float = 2.0):
        self.max_motion_intensity = max_motion_intensity
        self._prev_gray: np.ndarray | None = None
        self._motion_history: list[float] = []

    def analyze(self, frame: np.ndarray, rgb_mean: tuple[float, float, float] | None = None) -> dict:
        """Return signal quality metrics for a frame."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (160, 120), interpolation=cv2.INTER_AREA)

        motion = 0.0
        if self._prev_gray is not None:
            diff = cv2.absdiff(gray, self._prev_gray)
            motion = float(np.mean(diff)) / 255.0

        self._prev_gray = gray
        self._motion_history.append(motion)
        if len(self._motion_history) > 100:
            self._motion_history.pop(0)

        # Motion metric: outliers are > max_motion_intensity * std from mean
        if len(self._motion_history) > 10:
            arr = np.array(self._motion_history)
            mean_m = float(np.mean(arr))
            std_m = float(np.std(arr))
            threshold = mean_m + self.max_motion_intensity * std_m
            motion_excessive = motion > threshold if std_m > 0 else motion > 0.1
        else:
            motion_excessive = motion > 0.1

        # Signal quality inversely related to motion
        quality = max(0.0, 1.0 - min(motion, 0.5) / 0.5)

        return {
            "motion": motion,
            "motion_excessive": bool(motion_excessive),
            "quality": float(quality),
            "reliable": not motion_excessive and quality > 0.3,
        }

    def reset(self) -> None:
        self._prev_gray = None
        self._motion_history.clear()
