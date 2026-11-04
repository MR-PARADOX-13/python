
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MODEL_PATH = "models/face_landmarker.task"

options = vision.FaceLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=vision.RunningMode.VIDEO,
    num_faces=5,
    min_face_detection_confidence=0.4,
    min_face_presence_confidence=0.4,
    min_tracking_confidence=0.4,
)

landmarker = None
camera = None

try:
    landmarker = vision.FaceLandmarker.create_from_options(options)
    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        raise RuntimeError("Could not open webcam.")

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    print("Multi-face forehead ROI test started. Press Q to quit.")

    timestamp_ms = 0

    while True:
        success, frame = camera.read()
        if not success:
            print("Could not read webcam frame.")
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb,
        )

        timestamp_ms += 33
        result = landmarker.detect_for_video(mp_image, timestamp_ms)

        height, width = frame.shape[:2]
        faces = result.face_landmarks

        for face_id, points in enumerate(faces, start=1):
            # Face bounding box
            xs = [p.x for p in points]
            ys = [p.y for p in points]

            x1 = max(0, int(min(xs) * width))
            y1 = max(0, int(min(ys) * height))
            x2 = min(width - 1, int(max(xs) * width))
            y2 = min(height - 1, int(max(ys) * height))

            cv2.rectangle(
                frame, (x1, y1), (x2, y2), (0, 255, 0), 2
            )

            # Approximate forehead region using face landmarks.
            # Normalized coordinates are converted to pixels.
            forehead_indices = [10, 67, 69, 104, 108, 297, 299, 332, 337]
            forehead_points = [
                points[i] for i in forehead_indices if i < len(points)
            ]

            if forehead_points:
                fx = [p.x for p in forehead_points]
                fy = [p.y for p in forehead_points]

                # Create a conservative rectangle within the upper face.
                rx1 = int(min(fx) * width)
                rx2 = int(max(fx) * width)
                ry1 = int(min(fy) * height)
                ry2 = int(max(fy) * height)

                # Clip to image bounds
                rx1 = max(0, min(width - 1, rx1))
                rx2 = max(0, min(width - 1, rx2))
                ry1 = max(0, min(height - 1, ry1))
                ry2 = max(0, min(height - 1, ry2))

                if rx2 > rx1 and ry2 > ry1:
                    cv2.rectangle(
                        frame,
                        (rx1, ry1),
                        (rx2, ry2),
                        (255, 0, 0),
                        2,
                    )

            cv2.putText(
                frame,
                f"Face {face_id}",
                (x1, max(25, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )

        cv2.putText(
            frame,
            f"Faces: {len(faces)}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 255),
            2,
        )

        cv2.imshow("Multi-Face Forehead ROI Test", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    if camera is not None:
        camera.release()
    if landmarker is not None:
        landmarker.close()
    cv2.destroyAllWindows()
    print("Test stopped.")
