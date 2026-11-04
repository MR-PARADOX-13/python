"""Camera-based PPG / respiratory signal extraction using CHROM-inspired method.

Buffers RGB samples from a facial ROI and estimates HR and RR from the
chrominance signal, following the reference paper's approach:
- Multi-scale / face-guided ROI selection
- CHROM-style colour combination
- Bandpass filtering (0.7-3.0 Hz for HR)
- Vertical motion signal for respiration
- SNR-based quality evaluation
"""

from __future__ import annotations

from collections import deque
from typing import Optional

import numpy as np
from scipy.signal import butter, sosfiltfilt, periodogram


class VitalSignsProcessor:
    """Real-time HR and RR estimation from camera RGB samples."""

    def __init__(self, min_samples: int = 300, max_buffer: int = 900):
        self.min_samples = min_samples
        self._timestamps: deque = deque(maxlen=max_buffer)
        self._red: deque = deque(maxlen=max_buffer)
        self._green: deque = deque(maxlen=max_buffer)
        self._blue: deque = deque(maxlen=max_buffer)

    def add_sample(self, timestamp: float, r: float, g: float, b: float) -> None:
        self._timestamps.append(timestamp)
        self._red.append(r)
        self._green.append(g)
        self._blue.append(b)

    def _uniform_resample(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        n = len(self._timestamps)
        if n < self.min_samples:
            raise ValueError(f"Need {self.min_samples} samples, have {n}")

        t = np.array(self._timestamps, dtype=float)
        r = np.array(self._red, dtype=float)
        g = np.array(self._green, dtype=float)
        b = np.array(self._blue, dtype=float)

        valid = np.isfinite(t) & np.all(np.isfinite([r, g, b]), axis=0)
        t, r, g, b = t[valid], r[valid], g[valid], b[valid]

        if len(t) < self.min_samples:
            raise ValueError("Too few valid samples after filtering.")

        order = np.argsort(t)
        t, r, g, b = t[order], r[order], g[order], b[order]

        dt = np.diff(t)
        dt = dt[dt > 0]
        if len(dt) == 0:
            raise ValueError("Invalid timestamps.")
        fs = 1.0 / np.median(dt)

        uniform_t = np.arange(t[0], t[-1], 1.0 / fs)
        if len(uniform_t) < self.min_samples:
            raise ValueError("Insufficient uniformly resampled data.")

        r_u = np.interp(uniform_t, t, r)
        g_u = np.interp(uniform_t, t, g)
        b_u = np.interp(uniform_t, t, b)

        return uniform_t, r_u, g_u, b_u, fs

    def estimate_hr_rr(self) -> dict:
        """Estimate HR (bpm) and RR (breaths/min) from buffered signal."""
        try:
            uniform_t, r_u, g_u, b_u, fs = self._uniform_resample()
        except ValueError as exc:
            return {"hr": None, "rr": None, "error": str(exc), "fs": None}

        # Normalize channels
        means = np.mean([r_u, g_u, b_u], axis=1)
        if np.any(means <= 0):
            return {"hr": None, "rr": None, "error": "Non-positive channel means", "fs": None}
        rgb_norm = np.vstack([r_u, g_u, b_u]) / means[:, None] - 1.0
        r_n, g_n, b_n = rgb_norm

        # CHROM-style chrominance
        x = 3.0 * r_n - 2.0 * g_n
        y = 1.5 * r_n + g_n - 1.5 * b_n

        # Bandpass for pulse: 0.7-3.0 Hz (42-180 BPM)
        low_hz, high_hz = 0.7, min(3.0, fs * 0.45)
        if high_hz <= low_hz:
            return {"hr": None, "rr": None, "error": "Sampling rate too low", "fs": fs}

        sos = butter(3, [low_hz, high_hz], btype="bandpass", fs=fs, output="sos")
        x_f = sosfiltfilt(sos, x)
        y_f = sosfiltfilt(sos, y)

        y_std = np.std(y_f)
        if y_std < 1e-12:
            return {"hr": None, "rr": None, "error": "No colour variation", "fs": fs}

        alpha = np.std(x_f) / y_std
        pulse = x_f - alpha * y_f

        # HR from periodogram peak
        freqs, power = periodogram(pulse, fs=fs, window="hann", detrend="linear")
        band = (freqs >= low_hz) & (freqs <= high_hz)
        if not np.any(band):
            return {"hr": None, "rr": None, "error": "No HR band frequencies", "fs": fs}
        peak_hz = freqs[band][np.argmax(power[band])]
        hr_bpm = float(peak_hz * 60)

        # Respiratory signal: vertical motion proxy from green channel low-freq
        # Use the green channel low-frequency component (0.1-0.5 Hz = 6-30 brpm)
        rr_low, rr_high = 0.1, 0.5
        sos_rr = butter(3, [rr_low, rr_high], btype="bandpass", fs=fs, output="sos")
        resp = sosfiltfilt(sos_rr, g_n)
        freqs_rr, power_rr = periodogram(resp, fs=fs, window="hann", detrend="linear")
        band_rr = (freqs_rr >= rr_low) & (freqs_rr <= rr_high)
        if not np.any(band_rr):
            return {"hr": hr_bpm, "rr": None, "error": "No RR band frequencies", "fs": fs}
        peak_rr_hz = freqs_rr[band_rr][np.argmax(power_rr[band_rr])]
        rr_bpm = float(peak_rr_hz * 60)

        # Signal quality: pulse SNR estimate
        pulse_power = float(np.max(power[band]))
        total_power = float(np.sum(power))
        snr = pulse_power / (total_power + 1e-12)

        return {
            "hr": hr_bpm,
            "rr": rr_bpm,
            "error": None,
            "fs": fs,
            "snr": float(snr),
            "samples": len(uniform_t),
        }

    def reset(self) -> None:
        self._timestamps.clear()
        self._red.clear()
        self._green.clear()
        self._blue.clear()
