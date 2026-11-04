"""Temporal signal processing: CHROM and POS PPG extraction algorithms.

Each algorithm operates on RGB time series from a single skin patch and is
independently testable. No algorithm is combined blindly with another.

Implements:
- CHROM (de Haan & Zegers / CHROM-style chrominance combination)
- POS (Wang et al. plane-orthogonal-to-skin projection)
- Bandpass filtering, detrending, periodogram-based frequency estimation
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.signal import butter, sosfiltfilt, periodogram


@dataclass
class PPGResult:
    """Result of PPG signal processing on a patch."""
    algorithm: str  # "CHROM", "POS", or "DIS"
    pulse_signal: Optional[np.ndarray] = None
    timestamps: Optional[np.ndarray] = None
    fs: Optional[float] = None
    frequency_hz: Optional[float] = None
    bpm: Optional[float] = None
    power: Optional[np.ndarray] = None
    freqs: Optional[np.ndarray] = None
    snr: float = 0.0
    peak_prominence: float = 0.0
    valid: bool = False
    error: Optional[str] = None


def _uniform_resample(
    timestamps: np.ndarray,
    signals: np.ndarray,
    min_samples: int = 300,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Resample non-uniform signals onto a uniform time grid.

    Returns (uniform_t, uniform_signals, fs).
    """
    n = len(timestamps)
    if n < min_samples:
        raise ValueError(f"Need {min_samples} samples, have {n}")

    valid = np.isfinite(timestamps) & np.all(np.isfinite(signals), axis=1)
    t = timestamps[valid]
    sig = signals[valid]

    if len(t) < min_samples:
        raise ValueError("Too few valid samples after filtering.")

    order = np.argsort(t)
    t, sig = t[order], sig[order]

    dt = np.diff(t)
    dt = dt[dt > 0]
    if len(dt) == 0:
        raise ValueError("Invalid timestamps.")
    fs = 1.0 / np.median(dt)

    uniform_t = np.arange(t[0], t[-1], 1.0 / fs)
    if len(uniform_t) < min_samples:
        raise ValueError("Insufficient uniformly resampled data.")

    uniform_sig = np.column_stack([
        np.interp(uniform_t, t, sig[:, i]) for i in range(sig.shape[1])
    ])

    return uniform_t, uniform_sig, fs


def _bandpass(
    signal: np.ndarray,
    fs: float,
    low_hz: float,
    high_hz: float,
    order: int = 3,
) -> np.ndarray:
    """Zero-phase Butterworth bandpass filter."""
    high_hz = min(high_hz, fs * 0.45)
    if high_hz <= low_hz:
        raise ValueError("Sampling rate too low for band.")
    sos = butter(order, [low_hz, high_hz], btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, signal)


def _estimate_frequency(
    signal: np.ndarray,
    fs: float,
    low_hz: float,
    high_hz: float,
) -> tuple[Optional[float], Optional[np.ndarray], Optional[np.ndarray], float]:
    """Estimate dominant frequency via periodogram.

    Returns (peak_hz, freqs, power, snr).
    """
    freqs, power = periodogram(signal, fs=fs, window="hann", detrend="linear")
    band = (freqs >= low_hz) & (freqs <= high_hz)
    if not np.any(band):
        return None, freqs, power, 0.0

    band_power = power[band]
    peak_idx = np.argmax(band_power)
    peak_hz = float(freqs[band][peak_idx])

    # SNR: peak power / total band power
    peak_pwr = float(band_power[peak_idx])
    total_pwr = float(np.sum(band_power)) + 1e-12
    snr = peak_pwr / total_pwr

    return peak_hz, freqs, power, snr


def _chrom_combine(r_n: np.ndarray, g_n: np.ndarray, b_n: np.ndarray) -> np.ndarray:
    """CHROM-style chrominance combination.

    x = 3*r - 2*g
    y = 1.5*r + g - 1.5*b
    pulse = x - alpha*y, where alpha = std(x)/std(y)
    """
    x = 3.0 * r_n - 2.0 * g_n
    y = 1.5 * r_n + g_n - 1.5 * b_n
    y_std = np.std(y)
    if y_std < 1e-12:
        return x
    alpha = np.std(x) / y_std
    return x - alpha * y


def _pos_combine(r_n: np.ndarray, g_n: np.ndarray, b_n: np.ndarray) -> np.ndarray:
    """POS (Plane Orthogonal to Skin) projection.

    Projects normalized RGB onto two orthogonal planes and combines them
    to suppress non-pulse (skin-tone) components.
    """
    # Projection matrices from Wang et al. POS
    # P1 projects onto plane orthogonal to skin tone direction
    # Pulse component is the projection residual
    X = np.stack([r_n, g_n, b_n], axis=1)
    # Mean RGB direction (skin tone approx)
    mean_dir = np.array([1.0, 1.0, 1.0]) / np.sqrt(3.0)
    # Orthogonal basis for the plane
    proj = X - np.outer(X @ mean_dir, mean_dir)
    # Two orthogonal projections
    h1 = proj[:, 0] - proj[:, 1]  # R - G
    h2 = proj[:, 0] + proj[:, 1] - 2 * proj[:, 2]  # R + G - 2B
    # Combine with std weighting
    alpha = np.std(h1) / (np.std(h2) + 1e-12)
    return h1 - alpha * h2


def process_chrom(
    timestamps: np.ndarray,
    rgb: np.ndarray,
    min_samples: int = 300,
    low_hz: float = 0.7,
    high_hz: float = 3.0,
) -> PPGResult:
    """Run CHROM PPG extraction on RGB time series.

    Parameters
    ----------
    timestamps:
        Sample timestamps in seconds (non-uniform OK).
    rgb:
        (N, 3) array of R, G, B values.
    min_samples:
        Minimum samples required.
    low_hz, high_hz:
        Bandpass limits in Hz.
    """
    result = PPGResult(algorithm="CHROM")
    try:
        t_u, sig_u, fs = _uniform_resample(timestamps, rgb, min_samples)
        r_u = sig_u[:, 0]
        g_u = sig_u[:, 1]
        b_u = sig_u[:, 2]

        # Temporal normalisation: mean of each channel across all samples
        means = np.mean(sig_u, axis=0)
        if np.any(means <= 0):
            result.error = "Non-positive channel means"
            return result
        rgb_norm = sig_u / means - 1.0
        r_n, g_n, b_n = rgb_norm[:, 0], rgb_norm[:, 1], rgb_norm[:, 2]

        pulse = _chrom_combine(r_n, g_n, b_n)
        pulse = pulse - np.mean(pulse)  # detrend

        pulse_f = _bandpass(pulse, fs, low_hz, high_hz)

        peak_hz, freqs, power, snr = _estimate_frequency(pulse_f, fs, low_hz, high_hz)

        result.pulse_signal = pulse_f
        result.timestamps = t_u
        result.fs = fs
        result.freqs = freqs
        result.power = power
        result.snr = float(snr)

        if peak_hz is not None:
            result.frequency_hz = peak_hz
            result.bpm = float(peak_hz * 60.0)
            result.valid = True
        else:
            result.error = "No peak in HR band"
    except ValueError as exc:
        result.error = str(exc)

    return result


def process_pos(
    timestamps: np.ndarray,
    rgb: np.ndarray,
    min_samples: int = 300,
    low_hz: float = 0.7,
    high_hz: float = 3.0,
) -> PPGResult:
    """Run POS PPG extraction on RGB time series.

    Same interface as process_chrom.
    """
    result = PPGResult(algorithm="POS")
    try:
        t_u, sig_u, fs = _uniform_resample(timestamps, rgb, min_samples)
        r_u = sig_u[:, 0]
        g_u = sig_u[:, 1]
        b_u = sig_u[:, 2]

        means = np.mean(sig_u, axis=0)
        if np.any(means <= 0):
            result.error = "Non-positive channel means"
            return result
        rgb_norm = sig_u / means - 1.0
        r_n, g_n, b_n = rgb_norm[:, 0], rgb_norm[:, 1], rgb_norm[:, 2]

        pulse = _pos_combine(r_n, g_n, b_n)
        pulse = pulse - np.mean(pulse)

        pulse_f = _bandpass(pulse, fs, low_hz, high_hz)

        peak_hz, freqs, power, snr = _estimate_frequency(pulse_f, fs, low_hz, high_hz)

        result.pulse_signal = pulse_f
        result.timestamps = t_u
        result.fs = fs
        result.freqs = freqs
        result.power = power
        result.snr = float(snr)

        if peak_hz is not None:
            result.frequency_hz = peak_hz
            result.bpm = float(peak_hz * 60.0)
            result.valid = True
        else:
            result.error = "No peak in HR band"
    except ValueError as exc:
        result.error = str(exc)

    return result
