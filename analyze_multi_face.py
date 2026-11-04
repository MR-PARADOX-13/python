
import glob
import os

import pandas as pd
import matplotlib.pyplot as plt

# Find the latest recorded CSV
files = glob.glob("data/multi_face_rgb_*.csv")

if not files:
    raise FileNotFoundError(
        "No recording found in data/. Run multi_face_signal.py first."
    )

csv_path = max(files, key=os.path.getmtime)
df = pd.read_csv(csv_path)

print(f"Reading: {csv_path}")
print(f"Total samples: {len(df)}")
print(f"Faces in CSV: {sorted(df['face_number'].unique())}")

if df.empty:
    raise ValueError("The CSV contains no samples.")

channels = ["red_mean", "green_mean", "blue_mean"]
colors = ["red", "green", "blue"]

fig, axes = plt.subplots(
    len(channels), 1, figsize=(12, 9), sharex=True
)

for ax, channel, color in zip(axes, channels, colors):
    for face_id, group in df.groupby("face_number"):
        group = group.sort_values("timestamp_seconds")

        ax.plot(
            group["timestamp_seconds"],
            group[channel],
            label=f"Face {face_id}",
            linewidth=1,
        )

    ax.set_ylabel(channel.replace("_mean", "").capitalize())
    ax.grid(True, alpha=0.3)
    ax.legend()

axes[-1].set_xlabel("Elapsed time (seconds)")
fig.suptitle("Multi-Face Camera RGB Signals")
fig.tight_layout()

output_path = "data/multi_face_rgb_analysis.png"
fig.savefig(output_path, dpi=150)
print(f"Plot saved to: {output_path}")

plt.show()
