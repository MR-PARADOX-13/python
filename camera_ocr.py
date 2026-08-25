import cv2
import pytesseract

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()

    if not ret:
        print("Could not access camera")
        break

    # Convert camera frame to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # OCR
    text = pytesseract.image_to_string(gray).strip()

    # Display detected text
    if text:
        print("Detected:", text)

    cv2.imshow("Camera OCR", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()