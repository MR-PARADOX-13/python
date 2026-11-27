"""Tests for the 2-sigma motion-outlier rejection module."""

import numpy as np
import pytest

from motion_rejection import (
    MotionRejector,
    MotionRejectionResult,
    MotionRejectionStats,
)


class TestWarmup:
    def test_no_rejection_during_warmup(self):
        r = MotionRejector(warmup_frames=10)
        for _ in range(10):
            result = r.check(5.0)
            assert not result.rejected
            assert result.reason == "warmup"

    def test_warmup_builds_history(self):
        r = MotionRejector(warmup_frames=5)
        for _ in range(5):
            r.check(1.0)
        # Next check uses baseline
        result = r.check(1.0)
        assert result.reason != "warmup"


class TestRejection:
    def _warm(self, r, baseline=2.0):
        for _ in range(r.warmup_frames + 10):
            r.check(baseline + np.random.default_rng(0).normal(0, 0.01))

    def test_normal_motion_not_rejected(self):
        r = MotionRejector(warmup_frames=20, k_sigma=2.0)
        self._warm(r, baseline=2.0)
        result = r.check(2.0)
        assert not result.rejected

    def test_spike_rejected(self):
        r = MotionRejector(warmup_frames=20, k_sigma=2.0)
        self._warm(r, baseline=2.0)
        # A large spike far above baseline mean+2std must be rejected
        result = r.check(100.0)
        assert result.rejected
        assert result.reason == "Excessive motion"

    def test_rejected_value_preserved(self):
        r = MotionRejector(warmup_frames=20, k_sigma=2.0)
        self._warm(r, baseline=2.0)
        result = r.check(100.0, measurement_value=72.0)
        assert result.rejected
        assert result.raw_value_preserved == 72.0

    def test_threshold_is_mean_plus_k_sigma(self):
        r = MotionRejector(warmup_frames=20, k_sigma=2.0)
        self._warm(r, baseline=2.0)
        result = r.check(2.0)
        expected = result.mean_motion + 2.0 * result.std_motion
        assert result.threshold == pytest.approx(expected)

    def test_k_sigma_configurable(self):
        r = MotionRejector(warmup_frames=20, k_sigma=3.0)
        assert r.k_sigma == 3.0


class TestStats:
    def test_stats_track_rejections(self):
        r = MotionRejector(warmup_frames=10, k_sigma=2.0)
        for _ in range(20):
            r.check(2.0 + np.random.default_rng(1).normal(0, 0.01))
        r.check(100.0, measurement_value=80.0)
        assert r.stats.total_rejected >= 1
        assert 80.0 in r.stats.rejected_values

    def test_rejection_rate(self):
        r = MotionRejector(warmup_frames=5, k_sigma=2.0)
        for _ in range(10):
            r.check(2.0)
        r.check(100.0)
        assert 0.0 <= r.stats.rejection_rate <= 1.0

    def test_total_checks_counts_all(self):
        r = MotionRejector(warmup_frames=5)
        for _ in range(8):
            r.check(1.0)
        assert r.stats.total_checks == 8


class TestBaselineStability:
    def test_spike_does_not_poison_baseline(self):
        # After a spike is rejected, the baseline should remain low so a second
        # spike is still detected.
        r = MotionRejector(warmup_frames=20, k_sigma=2.0)
        for _ in range(30):
            r.check(2.0)
        r.check(100.0)   # rejected, not added to history
        result = r.check(100.0)  # should STILL be rejected
        assert result.rejected

    def test_min_std_floor(self):
        # Constant motion → std would be ~0; min_std floor prevents hypersensitivity
        r = MotionRejector(warmup_frames=20, k_sigma=2.0, min_std=0.5)
        for _ in range(30):
            r.check(2.0)
        result = r.check(2.1)  # tiny increase, within floor*2
        assert not result.rejected


class TestReset:
    def test_reset_clears_history_and_stats(self):
        r = MotionRejector(warmup_frames=5)
        for _ in range(10):
            r.check(2.0)
        r.reset()
        assert r.stats.total_checks == 0
        assert r.stats.total_rejected == 0
        # After reset, back in warmup
        assert r.check(2.0).reason == "warmup"
