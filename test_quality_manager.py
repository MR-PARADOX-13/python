"""Unit tests for quality_manager (measurement classification)."""

import unittest
from quality_manager import QualityManager, Measurement, MeasurementStatus


class TestQualityManager(unittest.TestCase):

    def setUp(self):
        self.qm = QualityManager(min_confidence=0.5, min_signal_quality=0.3)

    def test_valid_measurement(self):
        m = self.qm.classify(
            vital="HR", value=80.0, unit="bpm", source="camera",
            timestamp=10.0, confidence=0.9, signal_quality=0.8,
        )
        self.assertEqual(m.status, MeasurementStatus.VALID)
        self.assertEqual(m.value, 80.0)
        self.assertEqual(m.source, "camera")

    def test_low_confidence(self):
        m = self.qm.classify(
            vital="HR", value=80.0, unit="bpm", source="camera",
            timestamp=10.0, confidence=0.3, signal_quality=0.8,
        )
        self.assertEqual(m.status, MeasurementStatus.LOW_CONFIDENCE)
        self.assertEqual(m.value, 80.0)  # value preserved, not invalid

    def test_invalid_with_rejection(self):
        m = self.qm.classify(
            vital="HR", value=80.0, unit="bpm", source="camera",
            timestamp=10.0, confidence=0.9, signal_quality=0.8,
            rejection_reason="No patient detected",
        )
        self.assertEqual(m.status, MeasurementStatus.INVALID)
        self.assertIsNone(m.value)
        self.assertEqual(m.rejection_reason, "No patient detected")

    def test_not_available(self):
        m = self.qm.classify(
            vital="HR", value=None, unit="bpm", source="camera",
            timestamp=10.0, confidence=0.0, signal_quality=0.0,
        )
        self.assertEqual(m.status, MeasurementStatus.NOT_AVAILABLE)
        self.assertIsNone(m.value)

    def test_invalid_takes_precedence_over_value(self):
        """A rejection reason invalidates even a plausible value."""
        m = self.qm.classify(
            vital="HR", value=80.0, unit="bpm", source="camera",
            timestamp=10.0, confidence=0.9, signal_quality=0.8,
            rejection_reason="Excessive motion",
        )
        self.assertEqual(m.status, MeasurementStatus.INVALID)
        self.assertIsNone(m.value)

    def test_to_dict(self):
        m = self.qm.classify(
            vital="HR", value=80.0, unit="bpm", source="camera",
            timestamp=10.0, confidence=0.9, signal_quality=0.8,
        )
        d = m.to_dict()
        self.assertEqual(d["vital"], "HR")
        self.assertEqual(d["value"], 80.0)
        self.assertEqual(d["source"], "camera")
        self.assertEqual(d["status"], MeasurementStatus.VALID)
