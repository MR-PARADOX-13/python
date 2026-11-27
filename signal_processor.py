"""Temporal signal processing: CHROM, POS, and DIS PPG extraction algorithms.

Each algorithm operates on RGB time series from a single skin patch and is
independently testable. No algorithm is combined blindly with another.

Implements:
- CHROM (de Haan & Zegers chrominance combination)
- POS (Wang et al. plane-orthogonal-to-skin projection)
- DIS (Decompositional Image Signal — Wang et al. IEEE IoT 2024, main contribution)
- Bandpass filtering, detrending, periodogram-based frequency estimation

DIS reference:
  Wang et al., "Contactless Patient Care Using Hospital IoT:
  CCTV-Camera-Based Physiological Monitoring in ICU", IEEE IoT J., 2024.
  BVP signature [0.3, 0.8, 0.5], 4th-order Butterworth 0.4–3.0 Hz.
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


def process_dis(
    timestamps: np.ndarray,
    rgb: np.ndarray,
    optical_flow_v: Optional[np.ndarray] = None,
    min_samples: int = 300,
    low_hz: float = 0.4,
    high_hz: float = 3.0,
    order: int = 4,
    bvp_signature: tuple[float, float, float] = (0.3, 0.8, 0.5),
) -> PPGResult:
    """DIS (Decompositional Image Signal) PPG extraction.

    Paper: Wang et al., IEEE IoT 2024.

    Algorithm
    ---------
    1. Resample RGB onto a uniform grid.
    2. Compute normalized temporal derivatives: ΔC_i / mean(C_i).
    3. Project onto the BVP signature (R=0.3, G=0.8, B=0.5).
    4. Subtract motion component via OLS regression if optical flow provided.
    5. Integrate (cumulative sum) to recover the pulse-amplitude signal.
    6. Apply 4th-order zero-phase Butterworth 0.4–3.0 Hz.
    7. Estimate HR from periodogram peak.

    Parameters
    ----------
    timestamps:
        Sample timestamps in seconds (non-uniform OK).
    rgb:
        (N, 3) array of R, G, B channel means for the patch.
    optical_flow_v:
        (N,) vertical optical-flow signal for the same patch.
        Pass None when unavailable (degrades to motion-unaware projection).
    min_samples:
        Minimum samples required.
    low_hz, high_hz:
        Butterworth bandpass limits. Paper: 0.4–3.0 Hz.
    order:
        Butterworth filter order. Paper: 4.
    bvp_signature:
        (R, G, B) blood-volume-pulse weights. Paper: (0.3, 0.8, 0.5).
    """
    result = PPGResult(algorithm="DIS")
    try:
        t_u, sig_u, fs = _uniform_resample(timestamps, rgb, min_samples)

        means = np.mean(sig_u, axis=0)
        if np.any(means <= 0):
            result.error = "Non-positive channel means"
            return result

        # Step 1: Normalized temporal derivatives  ΔC_i / mean(C_i), shape (N-1, 3)
        dc = np.diff(sig_u, axis=0) / (means + 1e-12)
        dc_r, dc_g, dc_b = dc[:, 0], dc[:, 1], dc[:, 2]

        # Step 2: BVP projection onto normalized signature direction
        s = np.array(bvp_signature, dtype=float)
        s /= np.linalg.norm(s) + 1e-12
        pulse = s[0] * dc_r + s[1] * dc_g + s[2] * dc_b  # shape (N-1,)

        # Step 3: Motion subtraction via OLS regression
        if optical_flow_v is not None and len(optical_flow_v) > 1:
            n_deriv = len(pulse)
            if len(optical_flow_v) != n_deriv:
                x_in = np.linspace(0, 1, len(optical_flow_v))
                x_out = np.linspace(0, 1, n_deriv)
                motion = np.interp(x_out, x_in, optical_flow_v.astype(float))
            else:
                motion = optical_flow_v[:n_deriv].astype(float)
            motion -= np.mean(motion)
            motion_var = float(np.var(motion))
            if motion_var > 1e-12:
                alpha = float(np.cov(pulse, motion)[0, 1]) / motion_var
                pulse = pulse - alpha * motion

        # Step 4: Integrate (cumsum) to recover amplitude from derivatives
        pulse = np.cumsum(pulse)
        pulse -= np.mean(pulse)

        # Step 5: 4th-order Butterworth 0.4–3.0 Hz
        pulse_f = _bandpass(pulse, fs, low_hz, high_hz, order=order)

        peak_hz, freqs, power, snr = _estimate_frequency(pulse_f, fs, low_hz, high_hz)

        result.pulse_signal = pulse_f
        result.timestamps = t_u[1:]   # derivative has N-1 samples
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


def process_adaptive_hr(
    pulse_signal: np.ndarray,
    fs: float,
    initial_hr_bpm: float,
    adaptive_range_bpm: float = 25.0,
    low_hz: float = 0.4,
    high_hz: float = 3.0,
    order: int = 4,
) -> tuple[Optional[float], float]:
    """Second-pass adaptive bandpass around an initial HR estimate.

    Narrows the bandpass to [HR - range, HR + range] BPM and re-estimates.
    Paper: HR ±25 BPM adaptive range.

    Returns (refined_bpm, snr).
    """
    if initial_hr_bpm <= 0 or len(pulse_signal) < 10:
        return None, 0.0

    half = adaptive_range_bpm / 60.0
    lo = max(low_hz, initial_hr_bpm / 60.0 - half)
    hi = min(high_hz, initial_hr_bpm / 60.0 + half)

    if hi <= lo:
        return initial_hr_bpm, 0.0

    try:
        filtered = _bandpass(pulse_signal, fs, lo, hi, order=order)
        peak_hz, _, _, snr = _estimate_frequency(filtered, fs, lo, hi)
        if peak_hz is None:
            return initial_hr_bpm, 0.0
        return float(peak_hz * 60.0), float(snr)
    except Exception:
        return initial_hr_bpm, 0.0
