"""Respiratory-rate estimation from chest/abdomen movement.

Uses vertical motion signals from visible upper-body regions, filters within
configurable respiratory frequency limits, and estimates breathing cycles.

If the chest/abdomen is not visible (face-only webcam), reports NOT_AVAILABLE
rather than inventing a value.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np
from scipy.signal import butter, sosfiltfilt, periodogram


@dataclass
class RRMeasurement:
    """A respiratory-rate measurement with quality metadata."""
    value_brpm: Optional[float]
    source: str  # "camera" or "monitor"
    timestamp: float
    confidence: float
    signal_quality: float
    valid: bool
    rejection_reason: Optional[str] = None
    frequency_hz: Optional[float] = None


class REstimator:
    """Estimates respiratory rate from chest/abdomen vertical movement.

    Parameters
    ----------
    min_samples:
        Minimum samples required for estimation.
    low_hz, high_hz:
        Respiratory bandpass limits in Hz (default 0.13-0.5 Hz = 8-30 brpm).
    """

    def __init__(
        self,
        min_samples: int = 300,
        low_hz: float = 0.13,
        high_hz: float = 0.5,
    ):
        self.min_samples = min_samples
        self.low_hz = low_hz
        self.high_hz = high_hz
        self._motion_buffers: dict[str, dict] = {}

    def add_motion_sample(
        self,
        region_id: str,
        timestamp: float,
        vertical_motion: float,
    ) -> None:
        """Add a vertical motion sample for a chest/abdomen region."""
        if region_id not in self._motion_buffers:
            self._motion_buffers[region_id] = {
                "timestamps": [],
                "motion": [],
            }
        buf = self._motion_buffers[region_id]
        buf["timestamps"].append(timestamp)
        buf["motion"].append(vertical_motion)

    def _uniform_resample(
        self,
        timestamps: np.ndarray,
        signal: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        n = len(timestamps)
        if n < self.min_samples:
            raise ValueError(f"Need {self.min_samples} samples, have {n}")

        valid = np.isfinite(timestamps) & np.isfinite(signal)
        t = timestamps[valid]
        s = signal[valid]

        if len(t) < self.min_samples:
            raise ValueError("Too few valid samples.")

        order = np.argsort(t)
        t, s = t[order], s[order]

        dt = np.diff(t)
        dt = dt[dt > 0]
        if len(dt) == 0:
            raise ValueError("Invalid timestamps.")
        fs = 1.0 / np.median(dt)

        uniform_t = np.arange(t[0], t[-1], 1.0 / fs)
        if len(uniform_t) < self.min_samples:
            raise ValueError("Insufficient uniformly resampled data.")

        uniform_s = np.interp(uniform_t, t, s)
        return uniform_t, uniform_s, fs

    def estimate(
        self,
        region_id: str,
        timestamp: float,
        source: str = "camera",
        chest_visible: bool = False,
    ) -> RRMeasurement:
        """Estimate respiratory rate from a chest/abdomen region.

        Parameters
        ----------
        region_id:
            Identifier of the chest/abdomen region buffer.
        timestamp:
            Measurement timestamp.
        source:
            "camera" or "monitor".
        chest_visible:
            Whether the chest/abdomen is visible in the current frame.

        Returns
        -------
        RRMeasurement with value, confidence, quality, and validity.
        """
        if not chest_visible:
            return RRMeasurement(
                value_brpm=None,
                source=source,
                timestamp=timestamp,
                confidence=0.0,
                signal_quality=0.0,
                valid=False,
                rejection_reason="Chest/abdomen not visible",
            )

        buf = self._motion_buffers.get(region_id)
        if buf is None or len(buf["timestamps"]) < self.min_samples:
            return RRMeasurement(
                value_brpm=None,
                source=source,
                timestamp=timestamp,
                confidence=0.0,
                signal_quality=0.0,
                valid=False,
                rejection_reason="Insufficient motion samples",
            )

        timestamps = np.array(buf["timestamps"], dtype=float)
        motion = np.array(buf["motion"], dtype=float)

        try:
            t_u, s_u, fs = self._uniform_resample(timestamps, motion)
            s_u = s_u - np.mean(s_u)  # detrend

            sos = butter(
                3, [self.low_hz, self.high_hz],
                btype="bandpass", fs=fs, output="sos",
            )
            filtered = sosfiltfilt(sos, s_u)

            freqs, power = periodogram(filtered, fs=fs, window="hann", detrend="linear")
            band = (freqs >= self.low_hz) & (freqs <= self.high_hz)
            if not np.any(band):
                return RRMeasurement(
                    value_brpm=None,
                    source=source,
                    timestamp=timestamp,
                    confidence=0.0,
                    signal_quality=0.0,
                    valid=False,
                    rejection_reason="No respiratory frequency peak",
                )

            band_power = power[band]
            peak_idx = np.argmax(band_power)
            peak_hz = float(freqs[band][peak_idx])
            brpm = float(peak_hz * 60.0)

            # Quality: peak prominence
            peak_pwr = float(band_power[peak_idx])
            total_pwr = float(np.sum(band_power)) + 1e-12
            snr = peak_pwr / total_pwr
            median_pwr = float(np.median(band_power)) + 1e-12
            prominence = peak_pwr / median_pwr

            confidence = float(max(0.0, min(1.0, min(snr / 0.3, 1.0) * 0.7 + min(prominence / 5.0, 1.0) * 0.3)))

            # Physiological plausibility: 6-60 brpm
            if brpm < 6 or brpm > 60:
                return RRMeasurement(
                    value_brpm=None,
                    source=source,
                    timestamp=timestamp,
                    confidence=0.0,
                    signal_quality=float(snr),
                    valid=False,
                    rejection_reason="RR outside physiological range",
                    frequency_hz=peak_hz,
                )

            return RRMeasurement(
                value_brpm=brpm,
                source=source,
                timestamp=timestamp,
                confidence=confidence,
                signal_quality=float(snr),
                valid=True,
                frequency_hz=peak_hz,
            )

        except ValueError as exc:
            return RRMeasurement(
                value_brpm=None,
                source=source,
                timestamp=timestamp,
                confidence=0.0,
                signal_quality=0.0,
                valid=False,
                rejection_reason=str(exc),
            )

    def estimate_from_face_motion(
        self,
        vertical_motion_signal: np.ndarray,
        timestamps: np.ndarray,
        timestamp: float,
        source: str = "camera",
        face_only: bool = True,
    ) -> RRMeasurement:
        """Estimate RR from face vertical motion (fallback when chest not visible).

        Reports low confidence because face motion is not a reliable respiratory
        signal source. This is explicitly NOT a chest/abdomen measurement.
        """
        if face_only:
            return RRMeasurement(
                value_brpm=None,
                source=source,
                timestamp=timestamp,
                confidence=0.0,
                signal_quality=0.0,
                valid=False,
                rejection_reason="Chest/abdomen not visible; face-only motion is not a reliable respiratory signal",
            )
        # Same pipeline as estimate() but using the provided signal directly
        try:
            t_u, s_u, fs = self._uniform_resample(timestamps, vertical_motion_signal)
            s_u = s_u - np.mean(s_u)

            sos = butter(
                3, [self.low_hz, self.high_hz],
                btype="bandpass", fs=fs, output="sos",
            )
            filtered = sosfiltfilt(sos, s_u)

            freqs, power = periodogram(filtered, fs=fs, window="hann", detrend="linear")
            band = (freqs >= self.low_hz) & (freqs <= self.high_hz)
            if not np.any(band):
                return RRMeasurement(
                    value_brpm=None,
                    source=source,
                    timestamp=timestamp,
                    confidence=0.0,
                    signal_quality=0.0,
                    valid=False,
                    rejection_reason="No respiratory frequency peak",
                )

            band_power = power[band]
            peak_idx = np.argmax(band_power)
            peak_hz = float(freqs[band][peak_idx])
            brpm = float(peak_hz * 60.0)

            peak_pwr = float(band_power[peak_idx])
            total_pwr = float(np.sum(band_power)) + 1e-12
            snr = peak_pwr / total_pwr

            confidence = float(max(0.0, min(1.0, min(snr / 0.3, 1.0))))

            return RRMeasurement(
                value_brpm=brpm,
                source=source,
                timestamp=timestamp,
                confidence=confidence,
                signal_quality=float(snr),
                valid=True,
                frequency_hz=peak_hz,
            )

        except ValueError as exc:
            return RRMeasurement(
                value_brpm=None,
                source=source,
                timestamp=timestamp,
                confidence=0.0,
                signal_quality=0.0,
                valid=False,
                rejection_reason=str(exc),
            )

    def reset(self) -> None:
        self._motion_buffers.clear()
