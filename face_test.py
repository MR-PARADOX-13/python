
import cv2
import time
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Model file
MODEL_PATH = "models/face_landmarker.task"

# Configure MediaPipe for multiple faces
options = vision.FaceLandmarkerOptions(
    base_options=python.BaseOptions(
        model_asset_path=MODEL_PATH
    ),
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

    # Open the built-in webcam
    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        raise RuntimeError("Could not open webcam.")

    # Request a higher-resolution image for small/distant faces
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    print("Multiple-face detection started.")
    print("Move into the camera view. Press Q to quit.")

    start_time = time.monotonic()
    last_timestamp = -1

    while True:
        success, frame = camera.read()

        if not success:
            print("Could not read a webcam frame.")
            break

        # Convert OpenCV BGR image to RGB for MediaPipe
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb,
        )

        # MediaPipe VIDEO mode requires increasing timestamps
        timestamp_ms = int(
            (time.monotonic() - start_time) * 1000
        )
        timestamp_ms = max(timestamp_ms, last_timestamp + 1)
        last_timestamp = timestamp_ms

        result = landmarker.detect_for_video(
            mp_image,
            timestamp_ms,
        )

        height, width = frame.shape[:2]
        faces = result.face_landmarks

        # Draw a box around every detected face
        if faces:
            for face_number, landmarks in enumerate(faces, start=1):
                xs = [point.x for point in landmarks]
                ys = [point.y for point in landmarks]

                x1 = max(0, int(min(xs) * width))
                y1 = max(0, int(min(ys) * height))
                x2 = min(width - 1, int(max(xs) * width))
                y2 = min(height - 1, int(max(ys) * height))

                # Bounding box
                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2,
                )

                # Face label
                cv2.putText(
                    frame,
                    f"Face {face_number}",
                    (x1, max(25, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                )

            status = f"Faces detected: {len(faces)}"
            status_color = (0, 255, 255)

        else:
            status = "No face detected"
            status_color = (0, 0, 255)

        # Show face count
        cv2.putText(
            frame,
            status,
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            status_color,
            2,
        )

        cv2.imshow("Multiple Face Detection", frame)

        # Press Q to exit
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    if camera is not None:
        camera.release()

    if landmarker is not None:
        landmarker.close()

    cv2.destroyAllWindows()
    print("Face detection stopped.")
