"""Per-patch signal quality analysis and heatmap generation.

Computes SNR, spectral peak prominence, periodicity, motion contamination,
and signal stability for each skin patch. Generates spatial quality heatmaps
and saves timestamped heatmap images for later evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from scipy.signal import periodogram

from roi_extractor import Patch


@dataclass
class PatchQualityMetrics:
    """Quality metrics for a single patch."""
    patch_id: str
    region_type: str
    snr: float = 0.0
    peak_prominence: float = 0.0
    periodicity: float = 0.0
    motion_contamination: float = 0.0
    signal_stability: float = 0.0
    valid_sample_percentage: float = 0.0
    overall_quality: float = 0.0

    def to_dict(self) -> dict:
        return {
            "patch_id": self.patch_id,
            "region_type": self.region_type,
            "snr": self.snr,
            "peak_prominence": self.peak_prominence,
            "periodicity": self.periodicity,
            "motion_contamination": self.motion_contamination,
            "signal_stability": self.signal_stability,
            "valid_sample_percentage": self.valid_sample_percentage,
            "overall_quality": self.overall_quality,
        }


@dataclass
class QualityHeatmap:
    """A generated quality heatmap image."""
    name: str
    image: "cv2.Mat"  # type: ignore[name-defined]
    timestamp: float
    metadata: dict = field(default_factory=dict)


class SignalQualityAnalyzer:
    """Per-patch signal quality and heatmap generator.

    Parameters
    ----------
    output_dir:
        Directory to save timestamped heatmap images.
    min_snr:
        Minimum SNR for a patch to be considered reliable.
    min_periodicity:
        Minimum periodicity score for a patch to be reliable.
    max_motion:
        Maximum motion contamination (0-1) for a patch to be reliable.
    """

    def __init__(
        self,
        output_dir: Path | None = None,
        min_snr: float = 0.1,
        min_periodicity: float = 0.3,
        max_motion: float = 0.5,
    ):
        from config import DATA_DIR
        self.output_dir = output_dir or (DATA_DIR / "heatmaps")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.min_snr = min_snr
        self.min_periodicity = min_periodicity
        self.max_motion = max_motion
        self._prev_gray: Optional[np.ndarray] = None

    def evaluate_patch(
        self,
        patch: Patch,
        pulse_signal: Optional[np.ndarray],
        fs: Optional[float],
        frame: Optional["cv2.Mat"],
        timestamp: float,
    ) -> PatchQualityMetrics:
        """Compute quality metrics for a patch.

        Parameters
        ----------
        patch:
            The patch being evaluated.
        pulse_signal:
            Filtered pulse signal (from CHROM or POS).
        fs:
            Sampling frequency in Hz.
        frame:
            Current frame (for motion estimation).
        timestamp:
            Current timestamp.
        """
        metrics = PatchQualityMetrics(
            patch_id=patch.patch_id,
            region_type=patch.region_type,
        )

        # SNR from periodogram peak prominence
        if pulse_signal is not None and fs is not None and len(pulse_signal) > 10:
            pulse = pulse_signal - np.mean(pulse_signal)
            freqs, power = periodogram(pulse, fs=fs, window="hann", detrend="linear")

            # Focus on physiological band 0.5-4 Hz
            phys_band = (freqs >= 0.5) & (freqs <= 4.0)
            if np.any(phys_band):
                band_power = power[phys_band]
                peak_idx = np.argmax(band_power)
                peak_pwr = float(band_power[peak_idx])
                total_pwr = float(np.sum(band_power)) + 1e-12
                metrics.snr = peak_pwr / total_pwr

                # Peak prominence: ratio of peak to median band power
                median_pwr = float(np.median(band_power)) + 1e-12
                metrics.peak_prominence = peak_pwr / median_pwr

                # Periodicity: how concentrated power is at the peak
                top3 = np.sort(band_power)[-3:]
                metrics.periodicity = float(top3[-1] / (np.sum(top3) + 1e-12))

        # Signal stability: coefficient of variation of signal amplitude
        if pulse_signal is not None and len(pulse_signal) > 10:
            abs_signal = np.abs(pulse_signal - np.mean(pulse_signal))
            mean_amp = float(np.mean(abs_signal))
            std_amp = float(np.std(abs_signal))
            if mean_amp > 1e-6:
                metrics.signal_stability = float(1.0 / (1.0 + std_amp / mean_amp))
            else:
                metrics.signal_stability = 0.0

        # Motion contamination from frame differencing
        motion = 0.0
        if frame is not None and self._prev_gray is not None:
            x, y, w, h = patch.bbox
            fh, fw = frame.shape[:2]
            x = max(0, min(x, fw - 1))
            y = max(0, min(y, fh - 1))
            w = max(1, min(w, fw - x))
            h = max(1, min(h, fh - y))
            if w > 0 and h > 0:
                crop = frame[y:y + h, x:x + w]
                gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                gray = cv2.resize(gray, (40, 30), interpolation=cv2.INTER_AREA)
                prev = self._prev_gray
                if prev.shape == gray.shape:
                    diff = cv2.absdiff(gray, prev)
                    motion = float(np.mean(diff)) / 255.0
        self._prev_gray = None  # recomputed per frame outside
        metrics.motion_contamination = float(min(motion, 1.0))

        # Valid sample percentage (from patch tracking history)
        total = patch.frames_valid + patch.frames_invalid
        if total > 0:
            metrics.valid_sample_percentage = patch.frames_valid / total
        else:
            metrics.valid_sample_percentage = 1.0

        # Overall quality: weighted combination
        metrics.overall_quality = float(
            0.30 * min(metrics.snr / 0.5, 1.0)
            + 0.25 * min(metrics.peak_prominence / 5.0, 1.0)
            + 0.20 * metrics.periodicity
            + 0.15 * metrics.signal_stability
            + 0.10 * metrics.valid_sample_percentage
            - 0.20 * metrics.motion_contamination
        )
        metrics.overall_quality = float(max(0.0, min(1.0, metrics.overall_quality)))

        return metrics

    def generate_spatial_heatmap(
        self,
        frame_shape: tuple[int, int],
        patches: list[Patch],
        metrics_by_id: dict[str, PatchQualityMetrics],
        metric: str = "overall_quality",
    ) -> np.ndarray:
        """Generate a spatial heatmap from patch metrics.

        Returns a BGR heatmap image (same size as frame).
        """
        h, w = frame_shape[:2]
        heatmap = np.zeros((h, w), dtype=np.float32)
        count = np.zeros((h, w), dtype=np.float32)

        for patch in patches:
            m = metrics_by_id.get(patch.patch_id)
            if m is None:
                continue
            value = getattr(m, metric, 0.0)
            x, y, pw, ph = patch.bbox
            x = max(0, min(x, w - 1))
            y = max(0, min(y, h - 1))
            pw = max(1, min(pw, w - x))
            ph = max(1, min(ph, h - y))
            heatmap[y:y + ph, x:x + pw] += value
            count[y:y + ph, x:x + pw] += 1.0

        count = np.maximum(count, 1.0)
        heatmap = heatmap / count
        heatmap = np.nan_to_num(heatmap, nan=0.0, posinf=1.0, neginf=0.0)
        heatmap = np.clip(heatmap, 0.0, 1.0)

        color = cv2.applyColorMap((heatmap * 255).astype(np.uint8), cv2.COLORMAP_JET)
        return color

    def save_heatmap(
        self,
        heatmap_image: np.ndarray,
        name: str,
        timestamp: float,
        metadata: Optional[dict] = None,
    ) -> Path:
        """Save a heatmap image with a timestamped filename."""
        ts = datetime.fromtimestamp(timestamp, tz=timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
        path = self.output_dir / f"{name}_{ts}.png"
        cv2.imwrite(str(path), heatmap_image)
        return path

    def is_patch_reliable(self, metrics: PatchQualityMetrics) -> bool:
        """Return True if a patch meets reliability thresholds."""
        return (
            metrics.snr >= self.min_snr
            and metrics.periodicity >= self.min_periodicity
            and metrics.motion_contamination <= self.max_motion
        )
