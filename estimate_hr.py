
import glob
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.signal import butter, sosfiltfilt, periodogram


# Find the latest RGB recording
files = glob.glob("data/multi_face_rgb_*.csv")

if not files:
    raise FileNotFoundError("No RGB recordings found in data/.")

csv_path = max(files, key=os.path.getmtime)
df = pd.read_csv(csv_path)

print(f"Recording: {csv_path}")

# Select the face with the most samples
counts = df["face_number"].value_counts()

if counts.empty:
    raise ValueError("No face samples found.")

face_id = counts.idxmax()
face = df[df["face_number"] == face_id].copy()
face = face.sort_values("timestamp_seconds")

print(f"Analyzing face number: {face_id}")
print(f"Samples: {len(face)}")

# Convert columns to numeric arrays
t = face["timestamp_seconds"].to_numpy(dtype=float)
rgb = face[["red_mean", "green_mean", "blue_mean"]].to_numpy(
    dtype=float
)

# Remove invalid samples
valid = np.isfinite(t) & np.all(np.isfinite(rgb), axis=1)
t = t[valid]
rgb = rgb[valid]

if len(t) < 300:
    raise ValueError(
        "Too few samples. Record approximately 60 seconds first."
    )

# Estimate the actual sampling frequency
dt = np.diff(t)
dt = dt[dt > 0]

if len(dt) == 0:
    raise ValueError("Invalid timestamps.")

fs = 1.0 / np.median(dt)

print(f"Estimated sampling rate: {fs:.2f} Hz")

# Resample onto a uniform time grid.
# This avoids treating irregularly spaced detections as uniform samples.
uniform_t = np.arange(t[0], t[-1], 1.0 / fs)

if len(uniform_t) < 300:
    raise ValueError("Insufficient uniformly resampled data.")

channels = [
    np.interp(uniform_t, t, rgb[:, i])
    for i in range(3)
]

red, green, blue = channels

# Normalize each colour channel to reduce static brightness differences
red_n = red / (np.mean(red) + 1e-8) - 1
green_n = green / (np.mean(green) + 1e-8) - 1
blue_n = blue / (np.mean(blue) + 1e-8) - 1

# Simplified CHROM-inspired colour combination
x_signal = 3 * red_n - 2 * green_n
y_signal = 1.5 * red_n + green_n - 1.5 * blue_n

# Avoid division by zero
y_std = np.std(y_signal)

if y_std < 1e-8:
    raise ValueError("Colour signal has almost no variation.")

alpha = np.std(x_signal) / y_std
chrom = x_signal - alpha * y_signal

# Bandpass filter for an exploratory pulse search:
# 0.7–3.0 Hz corresponds to 42–180 BPM.
low_hz = 0.7
high_hz = min(3.0, fs * 0.45)

if high_hz <= low_hz:
    raise ValueError("Sampling frequency is too low.")

sos = butter(
    3,
    [low_hz, high_hz],
    btype="bandpass",
    fs=fs,
    output="sos",
)

filtered = sosfiltfilt(sos, chrom)

# Inspect the strongest frequency peak
frequencies, power = periodogram(
    filtered,
    fs=fs,
    window="hann",
    detrend="linear",
    scaling="spectrum",
)

band = (
    (frequencies >= low_hz)
    & (frequencies <= high_hz)
)

if not np.any(band):
    raise ValueError("No frequencies in the selected pulse band.")

band_indices = np.flatnonzero(band)
peak_index = band_indices[np.argmax(power[band])]
peak_hz = frequencies[peak_index]
candidate_bpm = peak_hz * 60

print(f"Experimental pulse candidate: {candidate_bpm:.1f} BPM")
print("This is an unvalidated signal peak, not a medical measurement.")

# Save plots
fig, axes = plt.subplots(3, 1, figsize=(12, 9))

axes[0].plot(uniform_t, green, linewidth=0.8)
axes[0].set_title("Raw Green-Channel Signal")
axes[0].set_ylabel("Intensity")
axes[0].grid(True, alpha=0.3)

axes[1].plot(uniform_t, filtered, linewidth=0.8)
axes[1].set_title("Filtered CHROM-Inspired Signal")
axes[1].set_ylabel("Amplitude")
axes[1].grid(True, alpha=0.3)

axes[2].plot(frequencies, power, linewidth=0.8)
axes[2].axvline(
    peak_hz,
    linestyle="--",
    label=f"Candidate: {candidate_bpm:.1f} BPM",
)
axes[2].set_xlim(0, 4)
axes[2].set_xlabel("Frequency (Hz)")
axes[2].set_ylabel("Power")
axes[2].set_title("Frequency Spectrum")
axes[2].legend()
axes[2].grid(True, alpha=0.3)

fig.tight_layout()

output_path = "data/heart_rate_analysis.png"
fig.savefig(output_path, dpi=150)

print(f"Analysis plot saved to: {output_path}")

plt.show()
