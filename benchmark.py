"""Research benchmarking: DIS vs CHROM vs POS, with latency/throughput metrics.

Compares the three PPG algorithms on synchronised RGB signals against a
reference HR (e.g. from a synchronised monitor or synthetic ground truth).

Reuses evaluation/metrics.py for MAE / RMSE / correlation / Bland–Altman.
Adds: success rate, valid-measurement rate, rejection rate, FPS, latency.

Reference tolerances (paper): HR ±5 BPM, BR ±3 breaths/min.

Does NOT fabricate reference measurements. The caller must supply real or
clearly-labelled synthetic ground truth. Results are comparison metrics only,
never clinical-accuracy claims.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

from signal_processor import process_chrom, process_pos, process_dis, PPGResult
from evaluation.metrics import mae, rmse, correlation, bland_altman

# Paper reference tolerances
HR_TOLERANCE_BPM = 5.0
BR_TOLERANCE_BRPM = 3.0

ALGORITHMS: dict[str, Callable] = {
    "DIS": process_dis,
    "CHROM": process_chrom,
    "POS": process_pos,
}


@dataclass
class AlgorithmBenchmark:
    """Benchmark results for a single algorithm."""
    algorithm: str
    n_trials: int = 0
    estimates: list[Optional[float]] = field(default_factory=list)
    references: list[Optional[float]] = field(default_factory=list)
    latencies_ms: list[float] = field(default_factory=list)
    # Derived metrics
    mae: Optional[float] = None
    rmse: Optional[float] = None
    correlation: Optional[float] = None
    bland_altman_mean_diff: Optional[float] = None
    bland_altman_loa_lower: Optional[float] = None
    bland_altman_loa_upper: Optional[float] = None
    success_rate: float = 0.0          # fraction within tolerance
    valid_rate: float = 0.0            # fraction that produced a value
    rejection_rate: float = 0.0        # fraction rejected (no value)
    mean_latency_ms: float = 0.0
    fps: float = 0.0

    def to_dict(self) -> dict:
        return {
            "algorithm": self.algorithm,
            "n_trials": self.n_trials,
            "mae": self.mae,
            "rmse": self.rmse,
            "correlation": self.correlation,
            "bland_altman_mean_diff": self.bland_altman_mean_diff,
            "bland_altman_loa_lower": self.bland_altman_loa_lower,
            "bland_altman_loa_upper": self.bland_altman_loa_upper,
            "success_rate": self.success_rate,
            "valid_rate": self.valid_rate,
            "rejection_rate": self.rejection_rate,
            "mean_latency_ms": self.mean_latency_ms,
            "fps": self.fps,
        }


def _finalize(bench: AlgorithmBenchmark, tolerance: float) -> AlgorithmBenchmark:
    """Compute derived metrics from collected estimates/references/latencies."""
    n = bench.n_trials
    est = np.array([v if v is not None else np.nan for v in bench.estimates], float)
    ref = np.array([v if v is not None else np.nan for v in bench.references], float)

    valid_count = int(np.count_nonzero(~np.isnan(est)))
    bench.valid_rate = valid_count / n if n else 0.0
    bench.rejection_rate = 1.0 - bench.valid_rate

    bench.mae = mae(est, ref)
    bench.rmse = rmse(est, ref)
    bench.correlation = correlation(est, ref)
    ba = bland_altman(est, ref)
    bench.bland_altman_mean_diff = ba["mean_diff"]
    bench.bland_altman_loa_lower = ba["loa_lower"]
    bench.bland_altman_loa_upper = ba["loa_upper"]

    # Success: paired, finite, within tolerance
    paired = ~np.isnan(est) & ~np.isnan(ref)
    if np.any(paired):
        within = np.abs(est[paired] - ref[paired]) <= tolerance
        bench.success_rate = float(np.count_nonzero(within)) / n if n else 0.0

    if bench.latencies_ms:
        bench.mean_latency_ms = float(np.mean(bench.latencies_ms))
        bench.fps = 1000.0 / bench.mean_latency_ms if bench.mean_latency_ms > 0 else 0.0

    return bench


def run_benchmark(
    trials: list[tuple[np.ndarray, np.ndarray, float]],
    algorithms: Optional[list[str]] = None,
    min_samples: int = 300,
    tolerance_bpm: float = HR_TOLERANCE_BPM,
) -> dict[str, AlgorithmBenchmark]:
    """Benchmark PPG algorithms over a set of trials.

    Parameters
    ----------
    trials:
        List of (timestamps, rgb, reference_hr_bpm). Each trial is one
        independent RGB window with a known reference HR.
    algorithms:
        Subset of {"DIS", "CHROM", "POS"}. Defaults to all three.
    min_samples:
        Minimum samples passed to each algorithm.
    tolerance_bpm:
        Success tolerance (paper: ±5 BPM for HR).

    Returns
    -------
    {algorithm_name: AlgorithmBenchmark}.
    """
    algos = algorithms or list(ALGORITHMS.keys())
    results = {name: AlgorithmBenchmark(algorithm=name) for name in algos}

    for timestamps, rgb, ref_hr in trials:
        for name in algos:
            fn = ALGORITHMS[name]
            bench = results[name]
            bench.n_trials += 1
            start = time.perf_counter()
            res: PPGResult = fn(timestamps, rgb, min_samples=min_samples)
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            bench.latencies_ms.append(elapsed_ms)
            bench.estimates.append(res.bpm if res.valid else None)
            bench.references.append(ref_hr)

    for name in algos:
        _finalize(results[name], tolerance_bpm)

    return results


def make_synthetic_trial(
    hr_bpm: float,
    n: int = 400,
    fs: float = 30.0,
    noise: float = 0.5,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Generate one synthetic RGB trial with a known HR (clearly synthetic).

    Returns (timestamps, rgb, reference_hr_bpm).
    """
    rng = np.random.default_rng(seed)
    t = np.arange(n) / fs
    hr_hz = hr_bpm / 60.0
    pulse = 0.02 * np.sin(2 * np.pi * hr_hz * t)
    r = 180.0 + 10.0 * pulse + rng.normal(0, noise, n)
    g = 120.0 + 8.0 * pulse + rng.normal(0, noise, n)
    b = 90.0 + 5.0 * pulse + rng.normal(0, noise, n)
    rgb = np.column_stack([r, g, b])
    return t, rgb, hr_bpm


def format_report(results: dict[str, AlgorithmBenchmark]) -> str:
    """Render a human-readable benchmark comparison table."""
    lines = [
        "=" * 72,
        "PPG ALGORITHM BENCHMARK (research comparison — not clinical validation)",
        "=" * 72,
        f"{'Algo':<6} {'MAE':>7} {'RMSE':>7} {'Corr':>6} {'Succ%':>6} "
        f"{'Valid%':>7} {'Lat(ms)':>8} {'FPS':>6}",
        "-" * 72,
    ]
    for name, b in results.items():
        mae_s = f"{b.mae:.2f}" if b.mae is not None else "n/a"
        rmse_s = f"{b.rmse:.2f}" if b.rmse is not None else "n/a"
        corr_s = f"{b.correlation:.2f}" if b.correlation is not None else "n/a"
        lines.append(
            f"{name:<6} {mae_s:>7} {rmse_s:>7} {corr_s:>6} "
            f"{b.success_rate * 100:>5.0f}% {b.valid_rate * 100:>6.0f}% "
            f"{b.mean_latency_ms:>8.2f} {b.fps:>6.1f}"
        )
    lines.append("=" * 72)
    return "\n".join(lines)


if __name__ == "__main__":
    # Demo run over a sweep of synthetic HRs
    trials = [
        make_synthetic_trial(hr, seed=i)
        for i, hr in enumerate([60, 72, 85, 100, 120])
    ]
    results = run_benchmark(trials)
    print(format_report(results))
