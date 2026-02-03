import cv2
from config.config import CONFIG
from core.camera import Camera
from core.facedetect import FaceDetector
from core.facerecog import FaceRecognizer
from core.localdb import LocalDB
import time

def main():
    cam = Camera(CONFIG["camera"]["source"])
    detector = FaceDetector()
    recog = FaceRecognizer(CONFIG)
    db = LocalDB()

    for frame in cam.frames():
        boxes, annotated = detector.detect(frame)
        # only process if faces detected
        cv2.imshow("Overwatch - Attendance", annotated)
        if not boxes:
            cv2.imshow("Overwatch - Attendance", annotated)
        else:
            print(f"Detected {len(boxes)} face(s)")
            for box in boxes:
                name = recog.recognize(frame, box)
                if name:
                    db.mark_present(name)
                    x, y, w, h = box
                    cv2.putText(annotated, name, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                    cv2.imshow("Overwatch - Attendance", annotated)

        cv2.imshow("Overwatch - Attendance", annotated)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cam.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
