"""Tests for email alert manager (test mode only)."""

import unittest
import tempfile
import os
from unittest.mock import patch
from email_alert_manager import EmailAlertManager
from config import AppConfig


class TestEmailAlertManager(unittest.TestCase):

    def setUp(self):
        self.config = AppConfig(
            email_sender="test@example.com",
            email_recipient="doctor@example.com",
            email_app_password="fakepassword",
            enable_email=True,
        )
        # Use temp file for sent alerts
        self._tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".json")
        self._tmp.close()
        # Patch the sent alerts file path
        import email_alert_manager
        self._orig_file = email_alert_manager.SENT_ALERTS_FILE
        email_alert_manager.SENT_ALERTS_FILE = self._tmp.name

    def tearDown(self):
        import email_alert_manager
        email_alert_manager.SENT_ALERTS_FILE = self._orig_file
        os.unlink(self._tmp.name)

    def test_test_mode_send(self):
        mgr = EmailAlertManager(self.config, test_mode=True)
        result = mgr.send_critical_alert(
            patient_id="PATIENT-001",
            abnormal_readings=[{
                "vital": "HR", "value": 140.0,
                "threshold_type": "HIGH", "threshold_value": 120.0,
                "severity": "critical",
            }],
            expected_ranges={"HR": "50-120"},
            patient_presence="PATIENT_PRESENT",
            signal_quality="0.9",
        )
        self.assertTrue(result["delivered"])

    def test_duplicate_prevention(self):
        mgr = EmailAlertManager(self.config, test_mode=True)
        readings = [{
            "vital": "HR", "value": 140.0,
            "threshold_type": "HIGH", "threshold_value": 120.0,
            "severity": "critical",
        }]
        # First send
        r1 = mgr.send_critical_alert(
            patient_id="PATIENT-001", abnormal_readings=readings,
            expected_ranges={"HR": "50-120"},
            patient_presence="PATIENT_PRESENT", signal_quality="0.9",
        )
        self.assertTrue(r1["delivered"])
        # Second send with same alert - should be duplicate
        r2 = mgr.send_critical_alert(
            patient_id="PATIENT-001", abnormal_readings=readings,
            expected_ranges={"HR": "50-120"},
            patient_presence="PATIENT_PRESENT", signal_quality="0.9",
        )
        self.assertFalse(r2["delivered"])
        self.assertEqual(r2["reason"], "duplicate_alert")

    def test_connection_test_mode(self):
        mgr = EmailAlertManager(self.config, test_mode=True)
        result = mgr.test_connection()
        self.assertTrue(result["success"])

    def test_missing_credentials(self):
        config_no_creds = AppConfig(
            email_sender="", email_recipient="", email_app_password="",
        )
        mgr = EmailAlertManager(config_no_creds, test_mode=False)
        result = mgr.test_connection()
        self.assertFalse(result["success"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
