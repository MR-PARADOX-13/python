
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt, periodogram

data = pd.read_csv("camera_signal.csv")

t = data["elapsed_seconds"].to_numpy(float)
rgb = data[["red_mean", "green_mean", "blue_mean"]].to_numpy(float)

valid = np.isfinite(t) & np.all(np.isfinite(rgb), axis=1)
t, rgb = t[valid], rgb[valid]

order = np.argsort(t)
t, rgb = t[order], rgb[order]
t, idx = np.unique(t, return_index=True)
rgb = rgb[idx]

if len(t) < 300 or t[-1] - t[0] < 20:
    raise ValueError("Need a longer recording for this experiment.")

# Resample RGB to a uniform time grid.
fs = 1.0 / np.median(np.diff(t))
tu = np.arange(t[0], t[-1], 1.0 / fs)
rgb_u = np.column_stack([
    np.interp(tu, t, rgb[:, i]) for i in range(3)
])

# Normalize each color channel by its mean.
means = np.mean(rgb_u, axis=0)
if np.any(means <= 0):
    raise ValueError("Invalid mean RGB values.")

rgb_norm = rgb_u / means - 1.0
r, g, b = rgb_norm.T

# CHROM-style chrominance signals.
x = 3.0 * r - 2.0 * g
y = 1.5 * r + g - 1.5 * b

# Band-limit both signals to a plausible pulse-frequency range.
sos = butter(
    3, [0.7, 3.0],
    btype="bandpass", fs=fs, output="sos"
)
x_f = sosfiltfilt(sos, x)
y_f = sosfiltfilt(sos, y)

# Standard deviation weighting used in CHROM-style processing.
alpha = np.std(x_f) / (np.std(y_f) + 1e-12)
pulse = x_f - alpha * y_f

freq, power = periodogram(pulse, fs=fs)
band = (freq >= 0.7) & (freq <= 3.0)

if not np.any(band):
    raise ValueError("No usable frequencies in the pulse range.")

candidate = freq[band][np.argmax(power[band])] * 60

print(f"Sampling rate: {fs:.2f} Hz")
print(f"Recording duration: {tu[-1] - tu[0]:.1f} s")
print(f"Experimental CHROM HR candidate: {candidate:.1f} BPM")
print("Warning: this is not a validated heart-rate measurement.")

fig, axes = plt.subplots(2, 1, figsize=(11, 7))

axes[0].plot(tu, g, label="Normalized green")
axes[0].set_title("Normalized green-channel signal")
axes[0].set_xlabel("Time (seconds)")
axes[0].grid(True)
axes[0].legend()

axes[1].plot(tu, pulse, label="CHROM-style signal")
axes[1].set_title("Experimental chrominance pulse signal")
axes[1].set_xlabel("Time (seconds)")
axes[1].grid(True)
axes[1].legend()

plt.tight_layout()
plt.savefig("chrom_analysis.png", dpi=150)
plt.show()

print("Saved plot to chrom_analysis.png")
