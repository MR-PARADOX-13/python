
import glob
import os
import pandas as pd

files = glob.glob("data/multi_face_rgb_*.csv")

if not files:
    raise FileNotFoundError("No RGB CSV found in data/")

csv_path = max(files, key=os.path.getmtime)
df = pd.read_csv(csv_path)

print(f"\nFile: {csv_path}")
print(f"Total rows: {len(df)}")

if df.empty:
    raise ValueError("CSV is empty.")

print(f"Time range: {df['timestamp_seconds'].min():.2f} to "
      f"{df['timestamp_seconds'].max():.2f} seconds")
print(f"Unique faces: {sorted(df['face_number'].unique())}")

for face_id, group in df.groupby("face_number"):
    group = group.sort_values("timestamp_seconds")
    times = group["timestamp_seconds"].to_numpy()
    duration = times[-1] - times[0]

    if len(times) > 1 and duration > 0:
        mean_fps = (len(times) - 1) / duration
        median_interval = pd.Series(times).diff().median()
        median_fps = 1 / median_interval if median_interval > 0 else 0

        print(f"\nFace {face_id}:")
        print(f"  Samples: {len(times)}")
        print(f"  Duration: {duration:.2f} seconds")
        print(f"  Average sampling rate: {mean_fps:.2f} Hz")
        print(f"  Median sampling rate: {median_fps:.2f} Hz")
    else:
        print(f"\nFace {face_id}: Not enough samples")

print("\nRGB summary:")
print(df[["red_mean", "green_mean", "blue_mean"]].describe())
