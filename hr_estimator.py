"""Heart-rate estimation from PPG signals using CHROM and POS.

Aggregates quality-weighted pulse signals from multiple patches, estimates
pulse frequency, converts to BPM, and reports confidence and quality.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from signal_processor import process_chrom, process_pos, process_dis, process_adaptive_hr, PPGResult
from signal_quality import PatchQualityMetrics


@dataclass
class HRMeasurement:
    """A heart-rate measurement with full quality metadata."""
    value_bpm: Optional[float]
    source: str  # "camera" or "monitor"
    timestamp: float
    confidence: float
    signal_quality: float
    snr: float
    selected_roi_count: int
    valid: bool
    rejection_reason: Optional[str] = None
    algorithm: str = "CHROM"
    frequency_hz: Optional[float] = None


class HREstimator:
    """Estimates heart rate from multi-patch PPG signals.

    Runs CHROM and POS independently on each patch, selects reliable
    patches via quality metrics, and aggregates using quality-weighted
    combination.
    """

    def __init__(
        self,
        min_samples: int = 300,
        low_hz: float = 0.4,
        high_hz: float = 3.0,
        min_patch_quality: float = 0.3,
        min_snr: float = 0.05,
        preferred_algorithm: str = "DIS",
    ):
        self.min_samples = min_samples
        self.low_hz = low_hz
        self.high_hz = high_hz
        self.min_patch_quality = min_patch_quality
        self.min_snr = min_snr
        self.preferred_algorithm = preferred_algorithm  # "DIS", "CHROM", or "POS"
        self._patch_buffers: dict[str, dict] = {}
        self._patch_motion: dict[str, list[float]] = {}  # patch_id -> vertical flow

    def add_sample(
        self,
        patch_id: str,
        region_type: str,
        timestamp: float,
        r: float,
        g: float,
        b: float,
        vertical_flow: Optional[float] = None,
    ) -> None:
        """Add an RGB sample (and optional optical-flow) for a patch."""
        if patch_id not in self._patch_buffers:
            self._patch_buffers[patch_id] = {
                "region_type": region_type,
                "timestamps": [],
                "rgb": [],
            }
        buf = self._patch_buffers[patch_id]
        buf["timestamps"].append(timestamp)
        buf["rgb"].append([r, g, b])
        if vertical_flow is not None:
            if patch_id not in self._patch_motion:
                self._patch_motion[patch_id] = []
            self._patch_motion[patch_id].append(vertical_flow)

    def _process_patch(
        self,
        patch_id: str,
    ) -> tuple[Optional[PPGResult], Optional[PPGResult], Optional[PPGResult]]:
        """Run DIS, CHROM, and POS on a patch buffer.

        Returns (dis_result, chrom_result, pos_result).
        DIS is the preferred algorithm; CHROM/POS are fallback benchmarks.
        """
        buf = self._patch_buffers.get(patch_id)
        if buf is None or len(buf["timestamps"]) < self.min_samples:
            return None, None, None

        timestamps = np.array(buf["timestamps"], dtype=float)
        rgb = np.array(buf["rgb"], dtype=float)

        # Optical flow for DIS motion subtraction (may be absent)
        motion_buf = self._patch_motion.get(patch_id)
        flow_v = np.array(motion_buf, dtype=float) if motion_buf else None

        dis_result = process_dis(
            timestamps, rgb,
            optical_flow_v=flow_v,
            min_samples=self.min_samples,
            low_hz=self.low_hz,
            high_hz=self.high_hz,
        )
        chrom_result = process_chrom(
            timestamps, rgb,
            min_samples=self.min_samples,
            low_hz=max(0.7, self.low_hz),
            high_hz=self.high_hz,
        )
        pos_result = process_pos(
            timestamps, rgb,
            min_samples=self.min_samples,
            low_hz=max(0.7, self.low_hz),
            high_hz=self.high_hz,
        )
        return dis_result, chrom_result, pos_result

    def estimate(
        self,
        patch_metrics: dict[str, PatchQualityMetrics],
        timestamp: float,
        source: str = "camera",
    ) -> HRMeasurement:
        """Estimate HR from all buffered patches.

        Parameters
        ----------
        patch_metrics:
            Quality metrics per patch ID (from SignalQualityAnalyzer).
        timestamp:
            Measurement timestamp.
        source:
            "camera" or "monitor".

        Returns
        -------
        HRMeasurement with value, confidence, quality, and validity.
        """
        rejection_reason: Optional[str] = None
        valid = False
        selected_count = 0

        # Collect valid patch results (DIS preferred, CHROM/POS as fallback)
        patch_results: list[tuple[str, PPGResult, PPGResult, PPGResult, float]] = []
        for patch_id, buf in self._patch_buffers.items():
            if len(buf["timestamps"]) < self.min_samples:
                continue
            metrics = patch_metrics.get(patch_id)
            if metrics is None:
                continue
            if metrics.overall_quality < self.min_patch_quality:
                continue
            if metrics.snr < self.min_snr:
                continue

            dis_result, chrom_result, pos_result = self._process_patch(patch_id)
            if dis_result is None and chrom_result is None:
                continue

            any_valid = (
                (dis_result is not None and dis_result.valid)
                or (chrom_result is not None and chrom_result.valid)
                or (pos_result is not None and pos_result.valid)
            )
            if not any_valid:
                continue

            selected_count += 1
            patch_results.append((patch_id, dis_result, chrom_result, pos_result, metrics.overall_quality))

        if selected_count == 0:
            if not self._patch_buffers:
                rejection_reason = "No patient detected"
            else:
                rejection_reason = "Insufficient signal quality"
            return HRMeasurement(
                value_bpm=None,
                source=source,
                timestamp=timestamp,
                confidence=0.0,
                signal_quality=0.0,
                snr=0.0,
                selected_roi_count=0,
                valid=False,
                rejection_reason=rejection_reason,
            )

        # Quality-weighted aggregation: DIS preferred, CHROM/POS as fallback
        dis_values: list[tuple[float, float]] = []
        chrom_values: list[tuple[float, float]] = []
        pos_values: list[tuple[float, float]] = []
        dis_snrs: list[float] = []
        chrom_snrs: list[float] = []
        pos_snrs: list[float] = []

        for patch_id, dis_result, chrom_result, pos_result, weight in patch_results:
            if dis_result is not None and dis_result.valid and dis_result.bpm is not None:
                dis_values.append((dis_result.bpm, weight))
                dis_snrs.append(dis_result.snr)
            if chrom_result is not None and chrom_result.valid and chrom_result.bpm is not None:
                chrom_values.append((chrom_result.bpm, weight))
                chrom_snrs.append(chrom_result.snr)
            if pos_result is not None and pos_result.valid and pos_result.bpm is not None:
                pos_values.append((pos_result.bpm, weight))
                pos_snrs.append(pos_result.snr)

        # DIS > CHROM > POS priority
        if dis_values:
            bpm, confidence, snr, freq = self._aggregate(dis_values, dis_snrs)
            algorithm = "DIS"
            # Adaptive second-pass refinement
            if bpm is not None:
                for patch_id, dis_result, _, _, _ in patch_results:
                    if dis_result and dis_result.valid and dis_result.pulse_signal is not None:
                        refined, refined_snr = process_adaptive_hr(
                            dis_result.pulse_signal, dis_result.fs or 30.0, bpm,
                        )
                        if refined is not None and refined_snr > snr:
                            bpm = refined
                            snr = refined_snr
                        break
        elif len(chrom_values) >= len(pos_values) and chrom_values:
            bpm, confidence, snr, freq = self._aggregate(chrom_values, chrom_snrs)
            algorithm = "CHROM"
        elif pos_values:
            bpm, confidence, snr, freq = self._aggregate(pos_values, pos_snrs)
            algorithm = "POS"
        else:
            return HRMeasurement(
                value_bpm=None,
                source=source,
                timestamp=timestamp,
                confidence=0.0,
                signal_quality=0.0,
                snr=0.0,
                selected_roi_count=selected_count,
                valid=False,
                rejection_reason="No valid frequency peak",
            )

        # Physiological plausibility check
        if bpm is not None and (bpm < 30 or bpm > 220):
            return HRMeasurement(
                value_bpm=None,
                source=source,
                timestamp=timestamp,
                confidence=0.0,
                signal_quality=snr,
                snr=snr,
                selected_roi_count=selected_count,
                valid=False,
                rejection_reason="HR outside physiological range",
                algorithm=algorithm,
                frequency_hz=freq,
            )

        valid = True
        return HRMeasurement(
            value_bpm=bpm,
            source=source,
            timestamp=timestamp,
            confidence=confidence,
            signal_quality=snr,
            snr=snr,
            selected_roi_count=selected_count,
            valid=True,
            algorithm=algorithm,
            frequency_hz=freq,
        )

    def _aggregate(
        self,
        values: list[tuple[float, float]],
        snrs: list[float],
    ) -> tuple[Optional[float], float, float, Optional[float]]:
        """Quality-weighted aggregation of BPM estimates.

        Returns (bpm, confidence, snr, frequency_hz).
        """
        if not values:
            return None, 0.0, 0.0, None

        total_weight = sum(w for _, w in values)
        if total_weight <= 0:
            return None, 0.0, 0.0, None

        weighted_bpm = sum(bpm * w for bpm, w in values) / total_weight
        avg_snr = float(np.mean(snrs)) if snrs else 0.0

        # Confidence: combination of agreement (low std) and SNR
        bpms = [bpm for bpm, _ in values]
        std_bpm = float(np.std(bpms)) if len(bpms) > 1 else 0.0
        agreement = float(1.0 / (1.0 + std_bpm))  # higher agreement = higher confidence
        snr_conf = float(min(avg_snr / 0.3, 1.0))
        confidence = float(max(0.0, min(1.0, 0.6 * agreement + 0.4 * snr_conf)))

        # Estimate dominant frequency from weighted mean BPM
        freq_hz = weighted_bpm / 60.0 if weighted_bpm else None

        return float(weighted_bpm), confidence, avg_snr, freq_hz

    def reset_patch(self, patch_id: str) -> None:
        """Reset the buffer for a specific patch."""
        self._patch_buffers.pop(patch_id, None)
        self._patch_motion.pop(patch_id, None)

    def reset(self) -> None:
        """Clear all patch buffers."""
        self._patch_buffers.clear()
        self._patch_motion.clear()
