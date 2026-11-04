"""Centralized abnormal-reading detection with configurable thresholds.

Tracks consecutive abnormal readings per vital sign to detect sustained
abnormalities and sudden changes. Rejects low-quality measurements.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from config import CRITICAL_THRESHOLDS, PERSISTENCE_FRAMES


@dataclass
class AbnormalReading:
    vital: str
    value: float
    threshold_type: str  # "LOW" or "HIGH"
    threshold_value: float
    severity: str  # "warning" or "critical"
    consecutive_count: int


@dataclass
class AbnormalityResult:
    abnormal: list[AbnormalReading] = field(default_factory=list)
    sustained: list[AbnormalReading] = field(default_factory=list)
    sudden_changes: list[AbnormalReading] = field(default_factory=list)
    rejected_low_quality: list[str] = field(default_factory=list)
    status: str = "NORMAL"


class AbnormalityDetector:
    """Evaluates vital signs against configurable thresholds."""

    def __init__(
        self,
        thresholds: Optional[dict] = None,
        persistence_frames: Optional[dict] = None,
    ):
        self.thresholds = thresholds or CRITICAL_THRESHOLDS
        self.persistence = persistence_frames or PERSISTENCE_FRAMES
        self._consecutive: dict[str, int] = {}
        self._last_values: dict[str, float] = {}

    def evaluate(
        self,
        readings: dict[str, float | None],
        signal_quality: float,
        min_quality: float = 0.5,
    ) -> AbnormalityResult:
        result = AbnormalityResult()

        # Reject low-quality measurements entirely
        if signal_quality < min_quality:
            result.rejected_low_quality = [
                k for k, v in readings.items() if v is not None
            ]
            result.status = "LOW_QUALITY"
            return result

        for vital, value in readings.items():
            if value is None:
                continue
            thr = self.thresholds.get(vital)
            if thr is None:
                continue

            low = thr.get("low")
            high = thr.get("high")

            severity = "normal"
            threshold_type: Optional[str] = None
            threshold_value: Optional[float] = None

            if low is not None and value < low:
                severity = "critical"
                threshold_type = "LOW"
                threshold_value = low
            elif high is not None and value > high:
                severity = "critical"
                threshold_type = "HIGH"
                threshold_value = high

            if threshold_type is not None:
                # Track consecutive abnormal readings
                prev = self._consecutive.get(vital, 0)
                self._consecutive[vital] = prev + 1

                reading = AbnormalReading(
                    vital=vital,
                    value=value,
                    threshold_type=threshold_type,
                    threshold_value=threshold_value,
                    severity=severity,
                    consecutive_count=self._consecutive[vital],
                )
                result.abnormal.append(reading)

                # Sustained: abnormal for persistence_frames consecutive readings
                if self._consecutive[vital] >= self.persistence.get(vital, 3):
                    result.sustained.append(reading)
                    result.status = "CRITICAL"
                else:
                    if result.status != "CRITICAL":
                        result.status = "WARNING"

                # Sudden change: large jump from last reading
                last = self._last_values.get(vital)
                if last is not None:
                    change = abs(value - last)
                    change_pct = change / abs(last) if last != 0 else float("inf")
                    if change_pct > 0.25:  # >25% sudden change
                        result.sudden_changes.append(reading)
            else:
                self._consecutive[vital] = 0

            self._last_values[vital] = value

        return result

    def reset_vital(self, vital: str) -> None:
        self._consecutive.pop(vital, None)
        self._last_values.pop(vital, None)
