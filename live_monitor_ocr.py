"""Continuous live OCR of a detected bedside-monitor screen.

Ties together monitor detection → screen extraction → OCR → parsing →
temporal reading tracking. Reuses the existing `monitor_parser.py` for
label-aware vital-sign parsing (no duplicate parser implementation).

Temporal rules (per the master spec):
- Associate each reading with a timestamp.
- Do NOT treat duplicate/unchanged frames as new independent measurements.
- Reject unstable / low-confidence OCR results.
- Maintain the last verified reading with its ORIGINAL timestamp.
- Mark stale readings explicitly; never silently carry old values forward
  as current measurements.

OCR status states:
  OCR_IDLE, OCR_PROCESSING, READINGS_AVAILABLE, LOW_CONFIDENCE, NO_READINGS
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from monitor_parser import parse_monitor_readings

# OCR pipeline states
OCR_IDLE = "OCR_IDLE"
OCR_PROCESSING = "OCR_PROCESSING"
READINGS_AVAILABLE = "READINGS_AVAILABLE"
LOW_CONFIDENCE = "LOW_CONFIDENCE"
NO_READINGS = "NO_READINGS"

VITALS = ("HR", "SPO2", "RR", "TEMP", "BP_SYS", "BP_DIA")


@dataclass
class TrackedReading:
    """A single vital-sign value with temporal provenance."""
    vital: str
    value: Optional[float]
    source_text: str = ""
    confidence: float = 0.0
    first_seen: float = 0.0        # timestamp this value was first observed
    last_confirmed: float = 0.0    # most recent frame that confirmed it
    is_stale: bool = False

    def to_dict(self) -> dict:
        return {
            "vital": self.vital,
            "value": self.value,
            "source_text": self.source_text,
            "confidence": self.confidence,
            "first_seen": self.first_seen,
            "last_confirmed": self.last_confirmed,
            "is_stale": self.is_stale,
            "source": "monitor_ocr",   # always distinguish from camera-derived
        }


@dataclass
class LiveOCRResult:
    """Result of one live-OCR pass over a monitor screen."""
    state: str = OCR_IDLE
    readings: dict[str, TrackedReading] = field(default_factory=dict)
    mean_confidence: float = 0.0
    raw_text: str = ""
    last_extraction_time: Optional[float] = None
    missing: list[str] = field(default_factory=list)
    changed_vitals: list[str] = field(default_factory=list)


class LiveMonitorOCR:
    """Continuous OCR with temporal consistency and stale-value tracking.

    Parameters
    ----------
    min_token_confidence:
        Minimum mean OCR token confidence (0..100) to accept a reading.
    stale_after_seconds:
        A confirmed reading not re-confirmed within this window is marked stale.
    min_confirmations:
        Number of consistent frames before a value is reported (debounce).
    """

    def __init__(
        self,
        min_token_confidence: float = 40.0,
        stale_after_seconds: float = 8.0,
        min_confirmations: int = 2,
    ):
        self.min_token_confidence = min_token_confidence
        self.stale_after_seconds = stale_after_seconds
        self.min_confirmations = min_confirmations
        self._tracked: dict[str, TrackedReading] = {}
        self._pending: dict[str, tuple[float, int]] = {}  # vital -> (value, count)
        self._last_extraction_time: Optional[float] = None

    def _ocr_image(self, ocr_ready: np.ndarray) -> tuple[str, float]:
        """Run Tesseract on the enhanced screen. Returns (text, mean_conf 0..100).

        Imported lazily so the module is testable without a Tesseract install.
        """
        try:
            import pytesseract
            from pytesseract import Output
        except Exception:
            return "", 0.0

        try:
            data = pytesseract.image_to_data(
                ocr_ready, config="--oem 3 --psm 6", output_type=Output.DICT
            )
        except Exception:
            return "", 0.0

        words = []
        confs = []
        for txt, conf in zip(data.get("text", []), data.get("conf", [])):
            if txt and txt.strip():
                words.append(txt)
                try:
                    c = float(conf)
                    if c >= 0:
                        confs.append(c)
                except (TypeError, ValueError):
                    pass
        text = " ".join(words)
        mean_conf = float(np.mean(confs)) if confs else 0.0
        return text, mean_conf

    def process(
        self,
        ocr_ready: Optional[np.ndarray],
        timestamp: Optional[float] = None,
    ) -> LiveOCRResult:
        """Process one extracted monitor screen.

        Parameters
        ----------
        ocr_ready:
            Enhanced grayscale screen image from MonitorScreenExtractor.
            None → no monitor available this frame.
        timestamp:
            Frame timestamp (seconds). Defaults to wall-clock time.

        Returns
        -------
        LiveOCRResult with tracked readings and OCR state.
        """
        ts = timestamp if timestamp is not None else time.time()

        if ocr_ready is None or ocr_ready.size == 0:
            self._mark_stale(ts)
            return LiveOCRResult(
                state=OCR_IDLE,
                readings=dict(self._tracked),
                last_extraction_time=self._last_extraction_time,
                missing=list(VITALS),
            )

        text, mean_conf = self._ocr_image(ocr_ready)
        result = LiveOCRResult(state=OCR_PROCESSING, raw_text=text,
                               mean_confidence=mean_conf)

        if mean_conf < self.min_token_confidence:
            self._mark_stale(ts)
            result.state = LOW_CONFIDENCE
            result.readings = dict(self._tracked)
            result.last_extraction_time = self._last_extraction_time
            result.missing = [v for v in VITALS if v not in self._tracked]
            return result

        parsed = parse_monitor_readings(text)
        changed = self._update_tracked(parsed.readings, mean_conf, ts)
        self._mark_stale(ts)
        self._last_extraction_time = ts

        result.readings = dict(self._tracked)
        result.changed_vitals = changed
        result.last_extraction_time = ts
        result.missing = [v for v in VITALS if v not in self._tracked]
        fresh = [r for r in self._tracked.values() if not r.is_stale]
        result.state = READINGS_AVAILABLE if fresh else NO_READINGS
        return result

    def _update_tracked(
        self,
        parsed_readings: dict,
        mean_conf: float,
        ts: float,
    ) -> list[str]:
        """Debounce + commit new readings. Returns list of changed vitals."""
        changed: list[str] = []
        for vital in VITALS:
            item = parsed_readings.get(vital)
            if not item:
                continue
            value = item.get("value") if isinstance(item, dict) else None
            source_text = item.get("source_text", "") if isinstance(item, dict) else ""
            if value is None:
                continue

            # Debounce: require N consistent confirmations before committing
            prev_pending = self._pending.get(vital)
            if prev_pending and abs(prev_pending[0] - value) < 1e-6:
                count = prev_pending[1] + 1
            else:
                count = 1
            self._pending[vital] = (value, count)

            if count < self.min_confirmations:
                continue

            existing = self._tracked.get(vital)
            if existing is not None and existing.value is not None and \
                    abs(existing.value - value) < 1e-6:
                # Same value re-confirmed → refresh confirmation time only
                existing.last_confirmed = ts
                existing.confidence = mean_conf
                existing.is_stale = False
            else:
                # New or changed value → new provenance
                self._tracked[vital] = TrackedReading(
                    vital=vital,
                    value=value,
                    source_text=source_text,
                    confidence=mean_conf,
                    first_seen=ts,
                    last_confirmed=ts,
                    is_stale=False,
                )
                changed.append(vital)
        return changed

    def _mark_stale(self, ts: float) -> None:
        """Flag readings not re-confirmed within the stale window."""
        for reading in self._tracked.values():
            if ts - reading.last_confirmed > self.stale_after_seconds:
                reading.is_stale = True

    def current_values(self, include_stale: bool = False) -> dict[str, Optional[float]]:
        """Return current vital → value mapping (fresh only by default)."""
        out: dict[str, Optional[float]] = {}
        for vital, reading in self._tracked.items():
            if reading.is_stale and not include_stale:
                continue
            out[vital] = reading.value
        return out

    def reset(self) -> None:
        self._tracked.clear()
        self._pending.clear()
        self._last_extraction_time = None
