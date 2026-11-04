"""Central measurement-quality manager.

Every measurement includes: value, source, timestamp, confidence, signal
quality, valid/invalid status, and rejection reason.

Status system:
- VALID: measurement passes all quality gates
- LOW_CONFIDENCE: measurement available but quality is marginal
- INVALID: measurement rejected (with reason)
- NOT_AVAILABLE: no data available (e.g. chest not visible, no patient)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional


class MeasurementStatus:
    VALID = "VALID"
    LOW_CONFIDENCE = "LOW_CONFIDENCE"
    INVALID = "INVALID"
    NOT_AVAILABLE = "NOT_AVAILABLE"


ALL_STATUSES = {
    MeasurementStatus.VALID,
    MeasurementStatus.LOW_CONFIDENCE,
    MeasurementStatus.INVALID,
    MeasurementStatus.NOT_AVAILABLE,
}

# Rejection reasons
REASON_NO_PATIENT = "No patient detected"
REASON_FACE_NOT_VISIBLE = "Face not visible"
REASON_INSUFFICIENT_SKIN = "Insufficient skin area"
REASON_EXCESSIVE_MOTION = "Excessive motion"
REASON_POOR_ILLUMINATION = "Poor illumination"
REASON_OCCLUSION = "Occlusion"
REASON_INSUFFICIENT_DURATION = "Insufficient recording duration"
REASON_WEAK_PERIODIC_SIGNAL = "Weak periodic signal"
REASON_LOW_SNR = "Low SNR"
REASON_UNSTABLE_TRACKING = "Unstable tracking"
REASON_CHEST_NOT_VISIBLE = "Chest/abdomen not visible"
REASON_OUTSIDE_PHYSIOLOGICAL_RANGE = "Outside physiological range"


@dataclass
class Measurement:
    """A single vital-sign measurement with full quality metadata."""
    vital: str  # "HR", "RR", "SPO2", "TEMP_C", "BP_SYS", "BP_DIA"
    value: Optional[float]
    unit: str
    source: str  # "camera" or "monitor"
    timestamp: float
    confidence: float
    signal_quality: float
    status: str
    rejection_reason: Optional[str] = None
    selected_roi_count: int = 0
    frequency_hz: Optional[float] = None

    def to_dict(self) -> dict:
        return {
            "vital": self.vital,
            "value": self.value,
            "unit": self.unit,
            "source": self.source,
            "timestamp": self.timestamp,
            "timestamp_iso": datetime.fromtimestamp(
                self.timestamp, tz=timezone.utc
            ).isoformat(),
            "confidence": self.confidence,
            "signal_quality": self.signal_quality,
            "status": self.status,
            "rejection_reason": self.rejection_reason,
            "selected_roi_count": self.selected_roi_count,
            "frequency_hz": self.frequency_hz,
        }

    @classmethod
    def invalid(
        cls,
        vital: str,
        unit: str,
        source: str,
        timestamp: float,
        rejection_reason: str,
    ) -> "Measurement":
        return cls(
            vital=vital,
            value=None,
            unit=unit,
            source=source,
            timestamp=timestamp,
            confidence=0.0,
            signal_quality=0.0,
            status=MeasurementStatus.INVALID,
            rejection_reason=rejection_reason,
        )

    @classmethod
    def not_available(
        cls,
        vital: str,
        unit: str,
        source: str,
        timestamp: float,
    ) -> "Measurement":
        return cls(
            vital=vital,
            value=None,
            unit=unit,
            source=source,
            timestamp=timestamp,
            confidence=0.0,
            signal_quality=0.0,
            status=MeasurementStatus.NOT_AVAILABLE,
            rejection_reason="No data available",
        )

    @classmethod
    def valid(
        cls,
        vital: str,
        value: float,
        unit: str,
        source: str,
        timestamp: float,
        confidence: float,
        signal_quality: float,
        selected_roi_count: int = 0,
        frequency_hz: Optional[float] = None,
    ) -> "Measurement":
        status = MeasurementStatus.VALID if confidence >= 0.5 else MeasurementStatus.LOW_CONFIDENCE
        return cls(
            vital=vital,
            value=value,
            unit=unit,
            source=source,
            timestamp=timestamp,
            confidence=confidence,
            signal_quality=signal_quality,
            status=status,
            selected_roi_count=selected_roi_count,
            frequency_hz=frequency_hz,
        )


class QualityManager:
    """Central quality manager that classifies measurements.

    Parameters
    ----------
    min_confidence:
        Minimum confidence for VALID status (below = LOW_CONFIDENCE).
    min_signal_quality:
        Minimum signal quality for VALID status.
    """

    def __init__(
        self,
        min_confidence: float = 0.5,
        min_signal_quality: float = 0.3,
    ):
        self.min_confidence = min_confidence
        self.min_signal_quality = min_signal_quality

    def classify(
        self,
        vital: str,
        value: Optional[float],
        unit: str,
        source: str,
        timestamp: float,
        confidence: float,
        signal_quality: float,
        rejection_reason: Optional[str] = None,
        selected_roi_count: int = 0,
        frequency_hz: Optional[float] = None,
    ) -> Measurement:
        """Classify a measurement into VALID / LOW_CONFIDENCE / INVALID / NOT_AVAILABLE.

        Never silently converts an invalid measurement into a valid one.
        """
        if rejection_reason is not None:
            return Measurement.invalid(
                vital=vital,
                unit=unit,
                source=source,
                timestamp=timestamp,
                rejection_reason=rejection_reason,
            )

        if value is None:
            return Measurement.not_available(
                vital=vital,
                unit=unit,
                source=source,
                timestamp=timestamp,
            )

        # Quality gates
        if confidence < self.min_confidence or signal_quality < self.min_signal_quality:
            return Measurement.valid(
                vital=vital,
                value=value,
                unit=unit,
                source=source,
                timestamp=timestamp,
                confidence=confidence,
                signal_quality=signal_quality,
                selected_roi_count=selected_roi_count,
                frequency_hz=frequency_hz,
            )
        # valid() sets LOW_CONFIDENCE when confidence < 0.5

        return Measurement.valid(
            vital=vital,
            value=value,
            unit=unit,
            source=source,
            timestamp=timestamp,
            confidence=confidence,
            signal_quality=signal_quality,
            selected_roi_count=selected_roi_count,
            frequency_hz=frequency_hz,
        )
