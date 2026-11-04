
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt, periodogram

data = pd.read_csv("camera_signal.csv")

t = data["elapsed_seconds"].to_numpy(float)
green = data["green_mean"].to_numpy(float)

valid = np.isfinite(t) & np.isfinite(green)
t, green = t[valid], green[valid]

order = np.argsort(t)
t, green = t[order], green[order]
t, idx = np.unique(t, return_index=True)
green = green[idx]

duration = t[-1] - t[0]
fs = 1 / np.median(np.diff(t))

print(f"Samples: {len(t)}")
print(f"Duration: {duration:.1f} s")
print(f"Median sampling rate: {fs:.2f} Hz")

# Resample onto a uniform grid
tu = np.arange(t[0], t[-1], 1 / fs)
g = np.interp(tu, t, green)

# Flag unusually large one-frame changes.
# This is a basic diagnostic, not a complete motion detector.
changes = np.abs(np.diff(g, prepend=g[0]))
baseline = np.median(changes)
mad = np.median(np.abs(changes - baseline))
threshold = baseline + 8 * max(1.4826 * mad, 1.0)
artifact = changes > threshold

print(f"Potential artifact samples: {artifact.sum()}")

# Show the signal and flagged samples
plt.figure(figsize=(12, 5))
plt.plot(tu, g, label="Green-channel intensity")
plt.scatter(
    tu[artifact], g[artifact],
    color="red", s=16, label="Potential artifacts"
)
plt.xlabel("Time (seconds)")
plt.ylabel("Mean green intensity")
plt.title("Signal quality inspection")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("signal_quality.png", dpi=150)
plt.show()

# Analyze only the longest contiguous segment without flagged samples.
# Avoid joining separated segments across artifacts.
good = ~artifact
edges = np.diff(np.r_[False, good, False].astype(int))
starts = np.where(edges == 1)[0]
ends = np.where(edges == -1)[0]

if len(starts) == 0:
    raise ValueError("No clean segment found. Record again with less movement.")

lengths = ends - starts
best = np.argmax(lengths)
a, b = starts[best], ends[best]

segment = g[a:b]
segment_t = tu[a:b]

if len(segment) < fs * 10:
    print("No clean segment of at least 10 seconds was found.")
    print("Try a new recording with steady lighting and less movement.")
else:
    # Remove the mean and filter the longest clean segment.
    segment = segment - np.mean(segment)
    sos = butter(
        3, [0.7, 3.0],
        btype="bandpass", fs=fs, output="sos"
    )
    filtered = sosfiltfilt(sos, segment)

    freq, power = periodogram(filtered, fs=fs)
    band = (freq >= 0.7) & (freq <= 3.0)

    candidate = freq[band][np.argmax(power[band])] * 60
    print(f"Longest clean segment: {len(segment) / fs:.1f} s")
    print(f"Experimental HR candidate: {candidate:.1f} BPM")
    print("This candidate is not validated and may still be wrong.")
