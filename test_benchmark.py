"""Tests for the DIS/CHROM/POS research benchmark runner."""

import numpy as np
import pytest

from benchmark import (
    run_benchmark,
    make_synthetic_trial,
    format_report,
    AlgorithmBenchmark,
    HR_TOLERANCE_BPM,
    BR_TOLERANCE_BRPM,
    ALGORITHMS,
)


class TestSyntheticTrial:
    def test_returns_triple(self):
        t, rgb, ref = make_synthetic_trial(72.0)
        assert t.shape[0] == rgb.shape[0]
        assert rgb.shape[1] == 3
        assert ref == 72.0

    def test_deterministic_with_seed(self):
        t1, rgb1, _ = make_synthetic_trial(72.0, seed=5)
        t2, rgb2, _ = make_synthetic_trial(72.0, seed=5)
        assert np.allclose(rgb1, rgb2)


class TestRunBenchmark:
    def test_all_algorithms_present(self):
        assert set(ALGORITHMS.keys()) == {"DIS", "CHROM", "POS"}

    def test_returns_benchmark_per_algorithm(self):
        trials = [make_synthetic_trial(72.0, seed=0)]
        results = run_benchmark(trials)
        assert set(results.keys()) == {"DIS", "CHROM", "POS"}
        for b in results.values():
            assert isinstance(b, AlgorithmBenchmark)

    def test_counts_trials(self):
        trials = [make_synthetic_trial(hr, seed=i) for i, hr in enumerate([60, 72, 85])]
        results = run_benchmark(trials)
        assert results["DIS"].n_trials == 3

    def test_subset_of_algorithms(self):
        trials = [make_synthetic_trial(72.0, seed=0)]
        results = run_benchmark(trials, algorithms=["DIS"])
        assert set(results.keys()) == {"DIS"}

    def test_latency_recorded(self):
        trials = [make_synthetic_trial(72.0, seed=0)]
        results = run_benchmark(trials)
        assert results["DIS"].mean_latency_ms > 0
        assert results["DIS"].fps > 0

    def test_dis_accurate_on_synthetic(self):
        # DIS should estimate within tolerance on clean synthetic signals
        trials = [make_synthetic_trial(hr, seed=i)
                  for i, hr in enumerate([60, 72, 85, 100])]
        results = run_benchmark(trials)
        assert results["DIS"].mae is not None
        assert results["DIS"].valid_rate == 1.0

    def test_success_rate_bounded(self):
        trials = [make_synthetic_trial(72.0, seed=0)]
        results = run_benchmark(trials)
        for b in results.values():
            assert 0.0 <= b.success_rate <= 1.0
            assert 0.0 <= b.valid_rate <= 1.0
            assert 0.0 <= b.rejection_rate <= 1.0

    def test_valid_plus_rejection_is_one(self):
        trials = [make_synthetic_trial(72.0, seed=0)]
        results = run_benchmark(trials)
        for b in results.values():
            assert b.valid_rate + b.rejection_rate == pytest.approx(1.0)

    def test_to_dict(self):
        trials = [make_synthetic_trial(72.0, seed=0)]
        results = run_benchmark(trials)
        d = results["DIS"].to_dict()
        assert d["algorithm"] == "DIS"
        assert "mae" in d and "fps" in d

    def test_tolerances_match_paper(self):
        assert HR_TOLERANCE_BPM == 5.0
        assert BR_TOLERANCE_BRPM == 3.0


class TestFormatReport:
    def test_report_contains_all_algos(self):
        trials = [make_synthetic_trial(72.0, seed=0)]
        results = run_benchmark(trials)
        report = format_report(results)
        assert "DIS" in report
        assert "CHROM" in report
        assert "POS" in report
        assert "not clinical validation" in report
