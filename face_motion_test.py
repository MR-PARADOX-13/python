
import cv2
import csv
import time
import os
import mediapipe as mp
import numpy as np

from datetime import datetime
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MODEL_PATH = "models/face_landmarker.task"
OUTPUT_DIR = "data"
RECORD_SECONDS = 30

os.makedirs(OUTPUT_DIR, exist_ok=True)

filename = os.path.join(
    OUTPUT_DIR,
    f"face_motion_{datetime.now():%Y%m%d_%H%M%S}.csv"
)

options = vision.FaceLandmarkerOptions(
    base_options=python.BaseOptions(
        model_asset_path=MODEL_PATH
    ),
    running_mode=vision.RunningMode.VIDEO,
    num_faces=1,
    min_face_detection_confidence=0.4,
    min_face_presence_confidence=0.4,
    min_tracking_confidence=0.4,
)

camera = cv2.VideoCapture(0)
if not camera.isOpened():
    raise RuntimeError("Could not open webcam")

landmarker = vision.FaceLandmarker.create_from_options(options)

previous_gray = None
start = time.monotonic()
last_timestamp_ms = -1

try:
    with open(filename, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([
            "timestamp_seconds",
            "vertical_motion",
            "horizontal_motion",
            "face_width",
            "face_height",
        ])

        while time.monotonic() - start < RECORD_SECONDS:
            ok, frame = camera.read()
            if not ok:
                break

            elapsed = time.monotonic() - start
            height, width = frame.shape[:2]

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb,
            )

            timestamp_ms = max(
                int(elapsed * 1000),
                last_timestamp_ms + 1,
            )
            last_timestamp_ms = timestamp_ms

            result = landmarker.detect_for_video(
                image, timestamp_ms
            )

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            if result.face_landmarks:
                landmarks = result.face_landmarks[0]

                xs = [p.x for p in landmarks]
                ys = [p.y for p in landmarks]

                x1 = max(0, int(min(xs) * width))
                x2 = min(width, int(max(xs) * width))
                y1 = max(0, int(min(ys) * height))
                y2 = min(height, int(max(ys) * height))

                if x2 > x1 and y2 > y1:
                    # Use a consistent central face region.
                    # This is an initial approximation, not the
                    # paper's complete respiration ROI selection.
                    xa = x1 + int((x2 - x1) * 0.2)
                    xb = x1 + int((x2 - x1) * 0.8)
                    ya = y1 + int((y2 - y1) * 0.2)
                    yb = y1 + int((y2 - y1) * 0.8)

                    if previous_gray is not None:
                        flow = cv2.calcOpticalFlowFarneback(
                            previous_gray[ya:yb, xa:xb],
                            gray[ya:yb, xa:xb],
                            None,
                            0.5, 3, 15, 3, 5, 1.2, 0
                        )

                        vertical = float(
                            np.median(flow[:, :, 1])
                        )
                        horizontal = float(
                            np.median(flow[:, :, 0])
                        )

                        writer.writerow([
                            round(elapsed, 4),
                            vertical,
                            horizontal,
                            xb - xa,
                            yb - ya,
                        ])

                        cv2.putText(
                            frame,
                            f"Face vertical motion: {vertical:.3f}",
                            (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            (0, 255, 0),
                            2,
                        )

                    cv2.rectangle(
                        frame, (xa, ya), (xb, yb),
                        (255, 0, 0), 2
                    )

            cv2.imshow("Face Motion Test", frame)
            previous_gray = gray

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

finally:
    camera.release()
    landmarker.close()
    cv2.destroyAllWindows()

print("Motion CSV saved to:", filename)
