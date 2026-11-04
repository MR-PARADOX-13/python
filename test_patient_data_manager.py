"""Tests for patient data manager."""

import unittest
import tempfile
import os
from pathlib import Path
from patient_data_manager import PatientDataManager
from config import DB_PATH


class TestPatientDataManager(unittest.TestCase):

    def setUp(self):
        self._tmpdb = tempfile.NamedTemporaryFile(delete=False, suffix=".db")
        self._tmpdb.close()
        self._tmpdir = tempfile.mkdtemp()
        self.mgr = PatientDataManager(db_path=Path(self._tmpdb.name),
                                      csv_dir=Path(self._tmpdir))

    def tearDown(self):
        os.unlink(self._tmpdb.name)
        import shutil
        shutil.rmtree(self._tmpdir)

    def test_record_vital(self):
        readings = {"HR": 80.0, "SPO2": 98.0, "RR": 16.0,
                    "TEMP_C": 36.8, "BP_SYS": 120.0, "BP_DIA": 80.0}
        self.mgr.record_vital(
            patient_id="PATIENT-001",
            readings=readings,
            signal_quality=0.9,
            patient_presence="PATIENT_PRESENT",
            camera_status="OK",
        )
        # Should not raise

    def test_record_abnormal_event(self):
        self.mgr.record_abnormal_event(
            patient_id="PATIENT-001",
            vital_name="HR",
            value=140.0,
            threshold_type="HIGH",
            severity="critical",
        )

    def test_record_email_alert(self):
        self.mgr.record_email_alert(
            patient_id="PATIENT-001",
            subject="Test Alert",
            delivered=True,
        )

    def test_record_camera_event(self):
        self.mgr.record_camera_event("DISCONNECTED", "Camera lost")

    def test_get_session_summary(self):
        readings = {"HR": 80.0, "SPO2": 98.0, "RR": 16.0,
                    "TEMP_C": 36.8, "BP_SYS": 120.0, "BP_DIA": 80.0}
        self.mgr.record_vital(
            patient_id="PATIENT-001", readings=readings,
            signal_quality=0.9, patient_presence="PATIENT_PRESENT",
            camera_status="OK",
        )
        summary = self.mgr.get_session_summary()
        self.assertIn("total_readings", summary)
        self.assertIn("abnormal_events", summary)
        self.assertIn("email_stats", summary)


if __name__ == "__main__":
    unittest.main(verbosity=2)
