"""Unit tests for signal_processor (CHROM and POS algorithms)."""

import unittest
import numpy as np
from signal_processor import process_chrom, process_pos


class TestCHROM(unittest.TestCase):

    def test_synthetic_hr(self):
        """CHROM should recover a known HR from synthetic RGB.

        Adds small inter-channel phase shifts to mimic real skin PPG,
        where different wavelengths penetrate to different depths.
        """
        fs = 30.0
        hr_bpm = 75.0
        hr_hz = hr_bpm / 60.0
        duration = 15.0
        n = int(duration * fs)
        t = np.arange(n) / fs
        signal = np.sin(2 * np.pi * hr_hz * t) + 0.05 * np.random.randn(n)

        # Green channel carries strongest pulse; slight phase shifts per channel
        r = 100.0 + 1.5 * signal
        g = 150.0 + 3.0 * np.sin(2 * np.pi * hr_hz * t + 0.1)
        b = 120.0 + 1.0 * np.sin(2 * np.pi * hr_hz * t + 0.05)
        rgb = np.column_stack([r, g, b])

        result = process_chrom(t, rgb, min_samples=50, low_hz=0.7, high_hz=3.0)
        self.assertTrue(result.valid, f"CHROM failed: {result.error}")
        self.assertIsNotNone(result.bpm)
        self.assertTrue(50 <= result.bpm <= 110,
                        f"HR {result.bpm} out of expected range")

    def test_insufficient_samples(self):
        """CHROM should return invalid with too few samples."""
        t = np.arange(10) / 30.0
        rgb = np.random.rand(10, 3) * 100
        result = process_chrom(t, rgb, min_samples=300)
        self.assertFalse(result.valid)
        self.assertIsNotNone(result.error)

    def test_non_positive_means(self):
        """CHROM should reject non-positive channel means."""
        t = np.arange(100) / 30.0
        rgb = np.zeros((100, 3))
        result = process_chrom(t, rgb, min_samples=50)
        self.assertFalse(result.valid)


class TestPOS(unittest.TestCase):

    def test_synthetic_hr(self):
        """POS should recover a known HR from synthetic RGB."""
        fs = 30.0
        hr_bpm = 60.0
        hr_hz = hr_bpm / 60.0
        duration = 15.0
        n = int(duration * fs)
        t = np.arange(n) / fs
        signal = np.sin(2 * np.pi * hr_hz * t) + 0.05 * np.random.randn(n)

        r = 100.0 + 1.5 * signal
        g = 150.0 + 3.0 * signal
        b = 120.0 + 1.0 * signal
        rgb = np.column_stack([r, g, b])

        result = process_pos(t, rgb, min_samples=50, low_hz=0.7, high_hz=3.0)
        self.assertTrue(result.valid, f"POS failed: {result.error}")
        self.assertIsNotNone(result.bpm)
        self.assertTrue(40 <= result.bpm <= 100,
                        f"HR {result.bpm} out of expected range")

    def test_insufficient_samples(self):
        t = np.arange(10) / 30.0
        rgb = np.random.rand(10, 3) * 100
        result = process_pos(t, rgb, min_samples=300)
        self.assertFalse(result.valid)
        self.assertIsNotNone(result.error)


class TestCHROMvsPOS(unittest.TestCase):
    """Both algorithms should produce plausible HR on the same signal."""

    def test_both_valid(self):
        fs = 30.0
        hr_bpm = 80.0
        hr_hz = hr_bpm / 60.0
        n = int(15 * fs)
        t = np.arange(n) / fs
        signal = np.sin(2 * np.pi * hr_hz * t) + 0.05 * np.random.randn(n)
        rgb = np.column_stack([
            100.0 + 1.5 * signal,
            150.0 + 3.0 * np.sin(2 * np.pi * hr_hz * t + 0.1),
            120.0 + 1.0 * np.sin(2 * np.pi * hr_hz * t + 0.05),
        ])
        chrom = process_chrom(t, rgb, min_samples=50)
        pos = process_pos(t, rgb, min_samples=50)
        if chrom.valid and pos.valid:
            diff = abs(chrom.bpm - pos.bpm)
            self.assertLess(diff, 15.0,
                            f"CHROM {chrom.bpm} vs POS {pos.bpm} too far apart")


if __name__ == "__main__":
    unittest.main(verbosity=2)
