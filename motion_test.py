
import cv2
import csv
import time
import os
from datetime import datetime

# Settings
RECORD_SECONDS = 30
OUTPUT_DIR = "data"
os.makedirs(OUTPUT_DIR, exist_ok=True)

filename = os.path.join(
    OUTPUT_DIR,
    f"motion_test_{datetime.now():%Y%m%d_%H%M%S}.csv"
)

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    raise RuntimeError("Could not open webcam")

# Reduce the image size for faster processing
camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

previous_gray = None
start_time = time.monotonic()

try:
    with open(filename, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([
            "timestamp_seconds",
            "vertical_motion",
            "horizontal_motion"
        ])

        print("Motion test started. Press Q to stop.")

        while time.monotonic() - start_time < RECORD_SECONDS:
            success, frame = camera.read()

            if not success:
                print("Could not read webcam frame.")
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            elapsed = time.monotonic() - start_time

            if previous_gray is not None:
                flow = cv2.calcOpticalFlowFarneback(
                    previous_gray,
                    gray,
                    None,
                    0.5,
                    3,
                    15,
                    3,
                    5,
                    1.2,
                    0
                )

                # Average estimated movement across the image
                horizontal = float(flow[:, :, 0].mean())
                vertical = float(flow[:, :, 1].mean())

                writer.writerow([
                    round(elapsed, 4),
                    horizontal if False else vertical,
                    horizontal
                ])

                cv2.putText(
                    frame,
                    f"Vertical motion: {vertical:.4f}",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )

            cv2.imshow("Optical Flow Motion Test", frame)
            previous_gray = gray

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

finally:
    camera.release()
    cv2.destroyAllWindows()

print(f"Motion data saved to: {filename}")
