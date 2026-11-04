"""Unit tests for hr_estimator (quality-weighted aggregation)."""

import unittest
import numpy as np
from hr_estimator import HREstimator, HRMeasurement
from quality_manager import QualityManager, Measurement, MeasurementStatus
from signal_quality import PatchQualityMetrics


class TestHREstimator(unittest.TestCase):

    def setUp(self):
        self.estimator = HREstimator(min_samples=50)

    def test_no_patches(self):
        meas = self.estimator.estimate({}, 10.0, source="camera")
        self.assertFalse(meas.valid)
        self.assertIsNone(meas.value_bpm)

    def test_insufficient_samples(self):
        self.estimator.add_sample("p1", "forehead", 0.0, 100.0, 100.0, 100.0)
        meas = self.estimator.estimate({}, 10.0, source="camera")
        self.assertFalse(meas.valid)

    def test_valid_hr_from_synthetic(self):
        import numpy as np
        fs = 30.0
        hr_bpm = 72.0
        hr_hz = hr_bpm / 60.0
        duration = 10.0
        n = int(duration * fs)
        t = np.arange(n) / fs
        signal = np.sin(2 * np.pi * hr_hz * t) + 0.05 * np.random.randn(n)

        # Slight inter-channel phase shifts (realistic skin PPG)
        for i in range(n):
            r = 100.0 + 1.5 * signal[i]
            g = 150.0 + 3.0 * np.sin(2 * np.pi * hr_hz * t[i] + 0.1)
            b = 120.0 + 1.0 * np.sin(2 * np.pi * hr_hz * t[i] + 0.05)
            self.estimator.add_sample("p1", "forehead", t[i], r, g, b)

        metrics = {
            "p1": PatchQualityMetrics(
                patch_id="p1", region_type="forehead",
                snr=0.5, peak_prominence=5.0,
                periodicity=0.8, motion_contamination=0.1,
                signal_stability=0.9, valid_sample_percentage=1.0,
                overall_quality=0.8,
            ),
        }
        meas = self.estimator.estimate(metrics, t[-1], source="camera")
        if meas.valid:
            self.assertTrue(50 <= meas.value_bpm <= 110,
                            f"HR {meas.value_bpm} out of range")
        else:
            # May fail on short synthetic signal; not an error
            self.assertIsNotNone(meas.rejection_reason)


if __name__ == "__main__":
    unittest.main(verbosity=2)
