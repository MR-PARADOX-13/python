"""Tests for abnormality detector."""

import unittest
from abnormality_detector import AbnormalityDetector, AbnormalityResult
from config import CRITICAL_THRESHOLDS


class TestAbnormalityDetector(unittest.TestCase):

    def setUp(self):
        self.detector = AbnormalityDetector()

    def test_normal_readings(self):
        readings = {"HR": 80.0, "SPO2": 98.0, "RR": 16.0,
                    "TEMP_C": 36.8, "BP_SYS": 120.0, "BP_DIA": 80.0}
        result = self.detector.evaluate(readings, signal_quality=0.9)
        self.assertEqual(result.status, "NORMAL")
        self.assertEqual(len(result.abnormal), 0)

    def test_hr_critical_low(self):
        readings = {"HR": 40.0, "SPO2": 98.0, "RR": 16.0,
                    "TEMP_C": 36.8, "BP_SYS": 120.0, "BP_DIA": 80.0}
        result = self.detector.evaluate(readings, signal_quality=0.9)
        self.assertEqual(result.status, "WARNING")
        self.assertEqual(len(result.abnormal), 1)
        self.assertEqual(result.abnormal[0].vital, "HR")
        self.assertEqual(result.abnormal[0].threshold_type, "LOW")

    def test_hr_critical_high(self):
        readings = {"HR": 140.0, "SPO2": 98.0, "RR": 16.0,
                    "TEMP_C": 36.8, "BP_SYS": 120.0, "BP_DIA": 80.0}
        result = self.detector.evaluate(readings, signal_quality=0.9)
        self.assertEqual(result.status, "WARNING")
        self.assertEqual(result.abnormal[0].threshold_type, "HIGH")

    def test_rr_critical_low(self):
        readings = {"HR": 80.0, "SPO2": 98.0, "RR": 5.0,
                    "TEMP_C": 36.8, "BP_SYS": 120.0, "BP_DIA": 80.0}
        result = self.detector.evaluate(readings, signal_quality=0.9)
        self.assertEqual(result.abnormal[0].vital, "RR")
        self.assertEqual(result.abnormal[0].threshold_type, "LOW")

    def test_rr_critical_high(self):
        readings = {"HR": 80.0, "SPO2": 98.0, "RR": 40.0,
                    "TEMP_C": 36.8, "BP_SYS": 120.0, "BP_DIA": 80.0}
        result = self.detector.evaluate(readings, signal_quality=0.9)
        self.assertEqual(result.abnormal[0].vital, "RR")
        self.assertEqual(result.abnormal[0].threshold_type, "HIGH")

    def test_spo2_critical_low(self):
        readings = {"HR": 80.0, "SPO2": 88.0, "RR": 16.0,
                    "TEMP_C": 36.8, "BP_SYS": 120.0, "BP_DIA": 80.0}
        result = self.detector.evaluate(readings, signal_quality=0.9)
        self.assertEqual(result.abnormal[0].vital, "SPO2")
        self.assertEqual(result.abnormal[0].threshold_type, "LOW")

    def test_temp_critical_low(self):
        readings = {"HR": 80.0, "SPO2": 98.0, "RR": 16.0,
                    "TEMP_C": 34.0, "BP_SYS": 120.0, "BP_DIA": 80.0}
        result = self.detector.evaluate(readings, signal_quality=0.9)
        self.assertEqual(result.abnormal[0].vital, "TEMP_C")
        self.assertEqual(result.abnormal[0].threshold_type, "LOW")

    def test_temp_critical_high(self):
        readings = {"HR": 80.0, "SPO2": 98.0, "RR": 16.0,
                    "TEMP_C": 40.0, "BP_SYS": 120.0, "BP_DIA": 80.0}
        result = self.detector.evaluate(readings, signal_quality=0.9)
        self.assertEqual(result.abnormal[0].vital, "TEMP_C")
        self.assertEqual(result.abnormal[0].threshold_type, "HIGH")

    def test_bp_sys_critical_high(self):
        readings = {"HR": 80.0, "SPO2": 98.0, "RR": 16.0,
                    "TEMP_C": 36.8, "BP_SYS": 200.0, "BP_DIA": 80.0}
        result = self.detector.evaluate(readings, signal_quality=0.9)
        self.assertEqual(result.abnormal[0].vital, "BP_SYS")
        self.assertEqual(result.abnormal[0].threshold_type, "HIGH")

    def test_bp_dia_critical_high(self):
        readings = {"HR": 80.0, "SPO2": 98.0, "RR": 16.0,
                    "TEMP_C": 36.8, "BP_SYS": 120.0, "BP_DIA": 140.0}
        result = self.detector.evaluate(readings, signal_quality=0.9)
        self.assertEqual(result.abnormal[0].vital, "BP_DIA")
        self.assertEqual(result.abnormal[0].threshold_type, "HIGH")

    def test_low_quality_rejection(self):
        readings = {"HR": 40.0, "SPO2": 98.0, "RR": 16.0,
                    "TEMP_C": 36.8, "BP_SYS": 120.0, "BP_DIA": 80.0}
        result = self.detector.evaluate(readings, signal_quality=0.2)
        self.assertEqual(result.status, "LOW_QUALITY")
        self.assertEqual(len(result.abnormal), 0)

    def test_sustained_abnormality(self):
        readings = {"HR": 140.0, "SPO2": 98.0, "RR": 16.0,
                    "TEMP_C": 36.8, "BP_SYS": 120.0, "BP_DIA": 80.0}
        # Need persistence_frames (3) consecutive abnormal readings
        for _ in range(3):
            result = self.detector.evaluate(readings, signal_quality=0.9)
        self.assertEqual(result.status, "CRITICAL")
        self.assertEqual(len(result.sustained), 1)

    def test_multiple_abnormalities(self):
        readings = {"HR": 140.0, "SPO2": 88.0, "RR": 40.0,
                    "TEMP_C": 36.8, "BP_SYS": 120.0, "BP_DIA": 80.0}
        result = self.detector.evaluate(readings, signal_quality=0.9)
        self.assertEqual(len(result.abnormal), 3)

    def test_none_values_skipped(self):
        readings = {"HR": None, "SPO2": 98.0, "RR": None,
                    "TEMP_C": 36.8, "BP_SYS": None, "BP_DIA": 80.0}
        result = self.detector.evaluate(readings, signal_quality=0.9)
        self.assertEqual(result.status, "NORMAL")
        self.assertEqual(len(result.abnormal), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
