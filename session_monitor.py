"""Long-term monitoring session statistics.

Tracks timestamped physiological readings, signal-quality history, patient
tracking continuity, occlusion detection, measurement availability, and
session summaries.

Invalid and occluded intervals are excluded from valid measurement statistics.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

from config import DATA_DIR
from quality_manager import Measurement, MeasurementStatus


@dataclass
class SessionReading:
    """A single recorded reading in a session."""
    timestamp: float
    timestamp_iso: str
    vital: str
    value: Optional[float]
    source: str  # "camera" or "monitor"
    status: str
    confidence: float
    signal_quality: float
    rejection_reason: Optional[str] = None


@dataclass
class SessionStats:
    """Summary statistics for a monitoring session."""
    session_id: str
    patient_id: str
    start_time: Optional[str] = None
    end_time: Optional[str] = None
    total_duration_seconds: float = 0.0
    total_readings: int = 0
    valid_readings: int = 0
    low_confidence_readings: int = 0
    invalid_readings: int = 0
    not_available_readings: int = 0
    valid_measurement_percentage: float = 0.0
    average_hr: Optional[float] = None
    average_rr: Optional[float] = None
    min_hr: Optional[float] = None
    max_hr: Optional[float] = None
    min_rr: Optional[float] = None
    max_rr: Optional[float] = None
    signal_quality_trend: list[float] = field(default_factory=list)
    rejected_measurements: int = 0
    occlusion_intervals: int = 0
    measurement_gaps: int = 0


class SessionMonitor:
    """Tracks long-term monitoring session statistics.

    Parameters
    ----------
    session_id:
        Unique session identifier.
    patient_id:
        Patient identifier.
    """

    def __init__(self, session_id: str, patient_id: str):
        self.session_id = session_id
        self.patient_id = patient_id
        self._readings: list[SessionReading] = []
        self._start_time: Optional[float] = None
        self._end_time: Optional[float] = None
        self._last_valid_timestamp: Optional[float] = None
        self._occlusion_count = 0
        self._gap_count = 0

    def start(self) -> None:
        """Mark the session start time."""
        self._start_time = datetime.now(tz=timezone.utc).timestamp()

    def stop(self) -> None:
        """Mark the session end time."""
        self._end_time = datetime.now(tz=timezone.utc).timestamp()

    def record(self, measurement: Measurement) -> None:
        """Record a measurement in the session."""
        now = datetime.now(tz=timezone.utc)
        iso = now.isoformat()
        ts = measurement.timestamp

        self._readings.append(SessionReading(
            timestamp=ts,
            timestamp_iso=iso,
            vital=measurement.vital,
            value=measurement.value,
            source=measurement.source,
            status=measurement.status,
            confidence=measurement.confidence,
            signal_quality=measurement.signal_quality,
            rejection_reason=measurement.rejection_reason,
        ))

        self._end_time = ts

        if self._start_time is None:
            self._start_time = ts

        if measurement.status == MeasurementStatus.INVALID:
            self._occlusion_count += 1
        elif measurement.status == MeasurementStatus.NOT_AVAILABLE:
            self._gap_count += 1
        elif measurement.status in (MeasurementStatus.VALID, MeasurementStatus.LOW_CONFIDENCE):
            if self._last_valid_timestamp is not None:
                gap = ts - self._last_valid_timestamp
                if gap > 10.0:  # gap > 10 seconds
                    self._gap_count += 1
            self._last_valid_timestamp = ts

    def get_stats(self) -> SessionStats:
        """Compute session statistics."""
        readings = self._readings
        total = len(readings)
        valid_count = sum(1 for r in readings if r.status == MeasurementStatus.VALID)
        low_count = sum(1 for r in readings if r.status == MeasurementStatus.LOW_CONFIDENCE)
        invalid_count = sum(1 for r in readings if r.status == MeasurementStatus.INVALID)
        na_count = sum(1 for r in readings if r.status == MeasurementStatus.NOT_AVAILABLE)

        valid_pct = (valid_count / total * 100.0) if total > 0 else 0.0

        # HR/RR stats from valid readings only
        hr_values = [r.value for r in readings
                     if r.vital == "HR" and r.value is not None
                     and r.status in (MeasurementStatus.VALID, MeasurementStatus.LOW_CONFIDENCE)]
        rr_values = [r.value for r in readings
                     if r.vital == "RR" and r.value is not None
                     and r.status in (MeasurementStatus.VALID, MeasurementStatus.LOW_CONFIDENCE)]

        avg_hr = float(np_mean(hr_values)) if hr_values else None
        avg_rr = float(np_mean(rr_values)) if rr_values else None
        min_hr = float(min(hr_values)) if hr_values else None
        max_hr = float(max(hr_values)) if hr_values else None
        min_rr = float(min(rr_values)) if rr_values else None
        max_rr = float(max(rr_values)) if rr_values else None

        total_duration = 0.0
        if self._start_time is not None and self._end_time is not None:
            total_duration = self._end_time - self._start_time

        sq_trend = [r.signal_quality for r in readings]

        return SessionStats(
            session_id=self.session_id,
            patient_id=self.patient_id,
            start_time=datetime.fromtimestamp(self._start_time, tz=timezone.utc).isoformat() if self._start_time else None,
            end_time=datetime.fromtimestamp(self._end_time, tz=timezone.utc).isoformat() if self._end_time else None,
            total_duration_seconds=total_duration,
            total_readings=total,
            valid_readings=valid_count,
            low_confidence_readings=low_count,
            invalid_readings=invalid_count,
            not_available_readings=na_count,
            valid_measurement_percentage=valid_pct,
            average_hr=avg_hr,
            average_rr=avg_rr,
            min_hr=min_hr,
            max_hr=max_hr,
            min_rr=min_rr,
            max_rr=max_rr,
            signal_quality_trend=sq_trend,
            rejected_measurements=invalid_count + na_count,
            occlusion_intervals=self._occlusion_count,
            measurement_gaps=self._gap_count,
        )


def np_mean(values: list[float]) -> float:
    """Simple mean without numpy dependency."""
    return sum(values) / len(values) if values else 0.0
