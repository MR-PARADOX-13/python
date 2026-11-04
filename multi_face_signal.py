 
import cv2
import csv
import time
import os
import mediapipe as mp

from datetime import datetime
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# =========================
# CONFIGURATION
# =========================

MODEL_PATH = "models/face_landmarker.task"
OUTPUT_DIR = "data"
RECORD_SECONDS = 60
MAX_FACES = 5

os.makedirs(OUTPUT_DIR, exist_ok=True)

filename = os.path.join(
    OUTPUT_DIR,
    f"multi_face_rgb_{datetime.now():%Y%m%d_%H%M%S}.csv",
)


# =========================
# MEDIAPIPE SETUP
# =========================

options = vision.FaceLandmarkerOptions(
    base_options=python.BaseOptions(
        model_asset_path=MODEL_PATH
    ),
    running_mode=vision.RunningMode.VIDEO,
    num_faces=MAX_FACES,
    min_face_detection_confidence=0.4,
    min_face_presence_confidence=0.4,
    min_tracking_confidence=0.4,
)


# Approximate upper-face / forehead landmark indices
FOREHEAD_INDICES = [10, 67, 69, 104, 108, 297, 299, 332, 337]


# =========================
# MAIN RECORDING FUNCTION
# =========================

camera = None
landmarker = None
csv_file = None

try:
    landmarker = vision.FaceLandmarker.create_from_options(options)

    # Open the built-in webcam
    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        raise RuntimeError(
            "Could not open webcam. Check camera permissions."
        )

    # Request 720p; actual resolution depends on webcam support
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    csv_file = open(filename, "w", newline="")
    writer = csv.writer(csv_file)

    writer.writerow([
        "timestamp_seconds",
        "face_number",
        "red_mean",
        "green_mean",
        "blue_mean",
        "roi_pixels",
    ])

    start_time = time.monotonic()
    last_timestamp_ms = -1
    total_rows = 0

    print("\n" + "=" * 48)
    print(" MULTI-FACE RGB SIGNAL RECORDING")
    print("=" * 48)
    print(f"Duration: {RECORD_SECONDS} seconds")
    print(f"Maximum faces: {MAX_FACES}")
    print("Keep faces visible and lighting steady.")
    print("Press Q to stop early and save the CSV.\n")

    while True:
        elapsed = time.monotonic() - start_time

        # Stop automatically after the configured duration
        if elapsed >= RECORD_SECONDS:
            print("\nRecording duration completed.")
            break

        success, frame = camera.read()

        if not success:
            print("Could not read webcam frame.")
            break

        height, width = frame.shape[:2]

        # Convert BGR to RGB for MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame,
        )

        # Video timestamps must increase for every processed frame
        timestamp_ms = int(elapsed * 1000)
        timestamp_ms = max(timestamp_ms, last_timestamp_ms + 1)
        last_timestamp_ms = timestamp_ms

        result = landmarker.detect_for_video(
            mp_image,
            timestamp_ms,
        )

        faces = result.face_landmarks

        # Process each detected face
        for face_id, landmarks in enumerate(faces, start=1):

            forehead_points = [
                landmarks[i]
                for i in FOREHEAD_INDICES
                if i < len(landmarks)
            ]

            if not forehead_points:
                continue

            fx = [point.x for point in forehead_points]
            fy = [point.y for point in forehead_points]

            x1 = max(0, int(min(fx) * width))
            x2 = min(width, int(max(fx) * width))
            y1 = max(0, int(min(fy) * height))
            y2 = min(height, int(max(fy) * height))

            if x2 <= x1 or y2 <= y1:
                continue

            # Reduce edge contamination
            margin_x = int((x2 - x1) * 0.15)
            margin_y = int((y2 - y1) * 0.15)

            xa = x1 + margin_x
            xb = x2 - margin_x
            ya = y1 + margin_y
            yb = y2 - margin_y

            if xb <= xa or yb <= ya:
                continue

            # Crop from original BGR frame
            crop = frame[ya:yb, xa:xb]

            if crop.size == 0:
                continue

            pixels = crop.reshape(-1, 3)

            # Reject very dark and nearly saturated pixels
            valid_pixels = (
                (pixels.min(axis=1) > 10)
                & (pixels.max(axis=1) < 245)
            )

            pixels = pixels[valid_pixels]

            if len(pixels) < 20:
                continue

            # OpenCV channel order: Blue, Green, Red
            blue_mean, green_mean, red_mean = pixels.mean(axis=0)

            # Write one sample per detected face per frame
            writer.writerow([
                f"{elapsed:.4f}",
                face_id,
                f"{red_mean:.3f}",
                f"{green_mean:.3f}",
                f"{blue_mean:.3f}",
                len(pixels),
            ])

            total_rows += 1

            # Draw ROI and RGB values
            cv2.rectangle(
                frame,
                (xa, ya),
                (xb, yb),
                (255, 0, 0),
                2,
            )

            label = (
                f"Face {face_id} "
                f"R:{red_mean:.0f} "
                f"G:{green_mean:.0f} "
                f"B:{blue_mean:.0f}"
            )

            cv2.putText(
                frame,
                label,
                (xa, max(20, ya - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (0, 255, 0),
                1,
            )

        # Show progress and face count
        remaining = max(0, RECORD_SECONDS - elapsed)

        status = (
            f"Time left: {remaining:.1f}s | "
            f"Faces: {len(faces)} | Q: stop"
        )

        cv2.putText(
            frame,
            status,
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 255),
            2,
        )

        cv2.imshow("Multi-Face RGB Signal Capture", frame)

        # Flush periodically to reduce data loss if interrupted
        if int(elapsed) % 5 == 0:
            csv_file.flush()

        if cv2.waitKey(1) & 0xFF == ord("q"):
            print("\nRecording stopped by user.")
            break

finally:
    if csv_file is not None:
        csv_file.close()

    if camera is not None:
        camera.release()

    if landmarker is not None:
        landmarker.close()

    cv2.destroyAllWindows()

print("\n" + "=" * 48)
print(" RECORDING FINISHED")
print("=" * 48)
print(f"CSV saved to: {filename}")
print(f"Total RGB samples written: {total_rows}")
    