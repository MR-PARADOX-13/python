import cv2
import numpy as np

image = np.ones((300, 600, 3), dtype=np.uint8) * 255

cv2.putText(
    image,
    "HR 78",
    (100, 150),
    cv2.FONT_HERSHEY_SIMPLEX,
    3,
    (0, 0, 0),
    5
)

cv2.imwrite("test.png", image)

print("test.png created")