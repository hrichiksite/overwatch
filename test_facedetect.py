# test_facedetect.py
import cv2
from core.facedetect import FaceDetector

detector = FaceDetector()

cap = cv2.VideoCapture(0)
while True:
    ret, frame = cap.read()
    if not ret:
        break

    faces = detector.detect(frame, draw=True)
    print("Detected:", len(faces))

    cv2.imshow("Face Detection", frame)
    if cv2.waitKey(1) & 0xFF == 27:  # ESC to exit
        break

cap.release()
cv2.destroyAllWindows()
