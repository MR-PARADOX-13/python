"""Tests for patient tracker state machine."""

import unittest
from patient_tracker import (
    PatientTracker, PATIENT_PRESENT, PATIENT_TEMPORARILY_OCCLUDED,
    PATIENT_ABSENT, NO_CAMERA_SIGNAL, DETECTION_UNCERTAIN,
)
from config import AppConfig


class TestPatientTracker(unittest.TestCase):

    def setUp(self):
        self.config = AppConfig()
        self.tracker = PatientTracker(self.config)

    def _make_detection(self, x, y, w=50, h=50, conf=0.9):
        cx = x + w // 2
        cy = y + h // 2
        return {"bbox": (x, y, w, h), "confidence": conf, "center": (cx, cy)}

    def test_no_camera_signal(self):
        status = self.tracker.update([], camera_ok=False)
        self.assertEqual(status["state"], NO_CAMERA_SIGNAL)

    def test_no_detections_camera_ok(self):
        # Initially no camera signal
        self.tracker.update([], camera_ok=True)
        # After enough frames without detection -> absent
        for _ in range(40):
            self.tracker.update([], camera_ok=True)
        status = self.tracker.state()
        self.assertIn(status, (PATIENT_ABSENT, PATIENT_TEMPORARILY_OCCLUDED))

    def test_patient_present_in_bed(self):
        bed_region = (100, 100, 200, 200)
        det = self._make_detection(150, 150)
        status = self.tracker.update([det], camera_ok=True,
                                     bed_region=bed_region)
        self.assertEqual(status["state"], PATIENT_PRESENT)

    def test_person_not_in_bed_uncertain(self):
        bed_region = (100, 100, 200, 200)
        # Person far from bed region
        det = self._make_detection(500, 500)
        status = self.tracker.update([det], camera_ok=True,
                                     bed_region=bed_region)
        self.assertEqual(status["state"], DETECTION_UNCERTAIN)

    def test_tracks_count(self):
        det1 = self._make_detection(100, 100)
        det2 = self._make_detection(400, 400)
        status = self.tracker.update([det1, det2], camera_ok=True)
        self.assertEqual(status["track_count"], 2)

    def test_state_transitions(self):
        bed_region = (100, 100, 200, 200)
        det = self._make_detection(150, 150)
        # Present
        self.tracker.update([det], camera_ok=True, bed_region=bed_region)
        self.assertEqual(self.tracker.state(), PATIENT_PRESENT)
        # Absent after enough frames
        for _ in range(40):
            self.tracker.update([], camera_ok=True, bed_region=bed_region)
        state = self.tracker.state()
        self.assertIn(state, (PATIENT_ABSENT, PATIENT_TEMPORARILY_OCCLUDED))


if __name__ == "__main__":
    unittest.main(verbosity=2)
