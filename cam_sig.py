import cv2
import csv
import time
from datetime import datetime

camera = cv2.VideoCapture(0, cv2.CAP_V4L2)

if not camera.isOpened():
    raise RuntimeError("Could not open the built-in webcam.")

print("Keep your face still in good, steady lighting.")
print("A selection window will appear. Select a cheek or forehead region.")
print("Press ENTER or SPACE to confirm the region.")
print("Press Q to quit.")

ok, frame = camera.read()
if not ok:
    camera.release()
    raise RuntimeError("Could not capture an initial frame.")

roi = cv2.selectROI("Select skin region", frame, False, False)
cv2.destroyWindow("Select skin region")

x, y, w, h = map(int, roi)
if w == 0 or h == 0:
    camera.release()
    cv2.destroyAllWindows()
    raise RuntimeError("No region selected.")

filename = "camera_signal.csv"
start = time.monotonic()
samples = 0

with open(filename, "w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["elapsed_seconds", "red_mean", "green_mean", "blue_mean"])

    print("Collecting for 60 seconds. Press Q to stop early.")

    while time.monotonic() - start < 60:
        ok, frame = camera.read()
        if not ok:
            print("Frame capture failed.")
            break

        # OpenCV frames use BGR channel order.
        crop = frame[y:y+h, x:x+w]
        b, g, r = cv2.mean(crop)[:3]
        elapsed = time.monotonic() - start

        writer.writerow([elapsed, r, g, b])
        samples += 1

        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(
            frame, f"Recording: {elapsed:.1f}s / 60s",
            (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
            (0, 255, 0), 2
        )
        cv2.imshow("Camera Signal Collector", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

camera.release()
cv2.destroyAllWindows()

print(f"Saved {samples} samples to {filename}")

