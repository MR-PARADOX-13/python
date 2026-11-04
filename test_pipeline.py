
import unittest

from monitor_parser import parse_monitor_readings
from alert_rules import evaluate_demo_alerts


class TestMonitorPipeline(unittest.TestCase):

    def make_report(self, text):
        result = parse_monitor_readings(text)
        return {
            "readings": result.readings,
            "missing_measurements": result.missing,
            "errors": result.errors,
        }

    def test_normal_synthetic_readings(self):
        report = self.make_report(
            "HR 78, BP 120/80, SpO2 98%, TEMP 36.8 C, RR 16"
        )
        result = evaluate_demo_alerts(report)
        self.assertEqual(
            result["status"], "NO_DEMO_THRESHOLD_TRIGGERED"
        )

    def test_high_heart_rate(self):
        report = self.make_report(
            "HR 145, BP 120/80, SpO2 98%, TEMP 36.8 C, RR 16"
        )
        result = evaluate_demo_alerts(report)
        self.assertEqual(result["status"], "DEMO_ALERT")
        self.assertTrue(
            any("HR above" in item for item in result["alerts"])
        )

    def test_missing_measurements_require_review(self):
        report = self.make_report("HR 78, SpO2 98%")
        result = evaluate_demo_alerts(report)
        self.assertEqual(result["status"], "REVIEW_REQUIRED")
        self.assertEqual(result["alerts"], [])

    def test_invalid_reading_requires_review(self):
        report = self.make_report(
            "HR 450, BP 120/80, SpO2 98%, TEMP 36.8 C, RR 16"
        )
        result = evaluate_demo_alerts(report)
        self.assertEqual(result["status"], "REVIEW_REQUIRED")
        self.assertEqual(result["alerts"], [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
