import cv2
import mediapipe as mp
import math

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode


def calculate_angle(a, b, c):
    """
    Calculate angle ABC using three hand landmarks.
    """
    ba = (a.x - b.x, a.y - b.y)
    bc = (c.x - b.x, c.y - b.y)

    dot_product = ba[0] * bc[0] + ba[1] * bc[1]

    magnitude_ba = math.sqrt(ba[0] ** 2 + ba[1] ** 2)
    magnitude_bc = math.sqrt(bc[0] ** 2 + bc[1] ** 2)

    if magnitude_ba == 0 or magnitude_bc == 0:
        return 0

    cosine = dot_product / (magnitude_ba * magnitude_bc)

    # Avoid floating-point errors
    cosine = max(-1, min(1, cosine))

    return math.degrees(math.acos(cosine))


def count_fingers(hand):
    count = 0

    # --------------------------------
    # INDEX FINGER
    # --------------------------------
    index_angle = calculate_angle(
        hand[5],
        hand[6],
        hand[8]
    )

    if index_angle > 160:
        count += 1

    # --------------------------------
    # MIDDLE FINGER
    # --------------------------------
    middle_angle = calculate_angle(
        hand[9],
        hand[10],
        hand[12]
    )

    if middle_angle > 160:
        count += 1

    # --------------------------------
    # RING FINGER
    # --------------------------------
    ring_angle = calculate_angle(
        hand[13],
        hand[14],
        hand[16]
    )

    if ring_angle > 160:
        count += 1

    # --------------------------------
    # LITTLE FINGER
    # --------------------------------
    little_angle = calculate_angle(
        hand[17],
        hand[18],
        hand[20]
    )

    if little_angle > 160:
        count += 1

    # --------------------------------
    # THUMB
    # --------------------------------

    thumb_angle = calculate_angle(
        hand[2],
        hand[3],
        hand[4]
    )

    if thumb_angle > 150:
        count += 1

    return count


# --------------------------------
# MEDIAPIPE SETUP
# --------------------------------

options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path="hand_landmarker.task"
    ),
    running_mode=VisionRunningMode.IMAGE,
    num_hands=1
)


# --------------------------------
# CAMERA
# --------------------------------

with HandLandmarker.create_from_options(options) as landmarker:

    cap = cv2.VideoCapture(0)

    while True:

        ret, frame = cap.read()

        if not ret:
            print("Could not access camera")
            break

        # Mirror camera
        frame = cv2.flip(frame, 1)

        # BGR → RGB
        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        # Convert frame to MediaPipe image
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        # Detect hand
        result = landmarker.detect(mp_image)

        if result.hand_landmarks:

            hand = result.hand_landmarks[0]

            # Count fingers
            fingers = count_fingers(hand)

            # Print only when the number changes
            if "last_count" not in locals() or fingers != last_count:
                print("Fingers:", fingers)
                last_count = fingers

            # Draw landmarks
            for landmark in hand:

                h, w, _ = frame.shape

                x = int(landmark.x * w)
                y = int(landmark.y * h)

                cv2.circle(
                    frame,
                    (x, y),
                    5,
                    (0, 255, 0),
                    -1
                )

            # Display number on screen
            cv2.putText(
                frame,
                f"Fingers: {fingers}",
                (30, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.5,
                (0, 255, 0),
                3
            )

        cv2.imshow(
            "Finger Counter",
            frame
        )

        # Press Q to quit
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()