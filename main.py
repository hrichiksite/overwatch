import cv2
import logging
import os
import threading
from datetime import datetime
from config.config import CONFIG
from core.camera import Camera
from core.facedetect import FaceDetector
from core.facerecog import FaceRecognizer
from core.localdb import LocalDB
from collections import deque
import time

# Logging setup: per-run log file in ./logs/log_<timestamp>.log with rate-limiting filter
LOG_DIR = os.path.join(os.path.dirname(__file__), "logs")
os.makedirs(LOG_DIR, exist_ok=True)
start_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
log_path = os.path.join(LOG_DIR, f"log_{start_ts}.log")

class RateLimitFilter(logging.Filter):
    """Filters identical log messages so they are emitted at most once per interval (seconds)."""
    def __init__(self, interval_seconds=10):
        super().__init__()
        self.interval = interval_seconds
        self._last = {}
        self._lock = threading.Lock()

    def filter(self, record):
        try:
            msg = record.getMessage()
            key = (record.name, record.levelno, msg)
            now = time.time()
            with self._lock:
                last = self._last.get(key, 0)
                if (now - last) >= self.interval:
                    self._last[key] = now
                    return True
                return False
        except Exception:
            return True

# Configure root logger
logger = logging.getLogger()
logger.setLevel(logging.INFO)
formatter = logging.Formatter('%(asctime)s [%(levelname)s] %(name)s: %(message)s')

file_handler = logging.FileHandler(log_path)
file_handler.setFormatter(formatter)
file_handler.addFilter(RateLimitFilter(interval_seconds=10))
logger.addHandler(file_handler)

# Console handler (optional rate-limiting applied too to avoid console spam)
console_handler = logging.StreamHandler()
console_handler.setFormatter(formatter)
console_handler.addFilter(RateLimitFilter(interval_seconds=10))
logger.addHandler(console_handler)

def draw_attendance_bar(frame, attendance_history, width=260, bg_color=(30,30,30)):
    """Return new image with a solid left-side panel (outside frame) showing latest attendance names at top."""
    h, w, _ = frame.shape
    # New image wider by `width` on left
    import numpy as np
    new_w = w + width
    canvas = np.zeros((h, new_w, 3), dtype=frame.dtype)

    # Fill left panel with solid color
    canvas[:, :width] = bg_color

    # Copy original frame into right side
    canvas[:, width:width + w] = frame

    # Header in left panel
    cv2.putText(canvas, "Recent Attendance", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    y = 56
    for entry in attendance_history:
        name = entry[0] if isinstance(entry, (list, tuple)) else str(entry)
        cv2.putText(canvas, name, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 1)
        y += 28

    return canvas


def main():
    cam = Camera(CONFIG["camera"]["source"])
    detector = FaceDetector()
    recog = FaceRecognizer(CONFIG)
    db = LocalDB()
    
    # Track which names have been marked present (so we don't mark multiple times across re-IDs)
    marked_names = set()
    attendance_history = deque(maxlen=10)
    DEBOUNCE_SECONDS = 4

    for frame in cam.frames():
        # Use new detect method that returns tracked faces with IDs
        tracked_faces, matched, annotated = detector.detect(frame)
        
        # Process each tracked face (non-blocking)
        if tracked_faces:
            for face_id, (box, recognized_name, queued, processing) in tracked_faces.items():
                # If already recognized (has a name), skip API calls and mark attendance
                if recognized_name:
                    # consume any pending recognition result for this face (if any)
                    _ = detector.get_recognition_result(face_id)
                    # Mark attendance if not already
                    if recognized_name not in marked_names:
                        ts = db.mark_present(recognized_name)
                        if ts:
                            marked_names.add(recognized_name)
                            attendance_history.appendleft((recognized_name, ts))
                    continue

                # Only queue one cropped sample per face (non-blocking) if eligible
                if detector.tracker.can_attempt_recognition(face_id, DEBOUNCE_SECONDS) and not detector.tracker.is_queued(face_id):
                    queued = detector.queue_recognition(face_id, frame, box, recog)
                    if queued:
                        logger.info("[Queued] Face ID %s for recognition", face_id)

                # Check if recognition completed and update the name
                result = detector.get_recognition_result(face_id)
                if result:
                    logger.info("[Recognized] Face ID %s as %s", face_id, result)
                    # tracker.update_face_name already called by worker, but ensure timestamp
                    detector.tracker.update_face_name(face_id, result)
                    ts = db.mark_present(result)
                    if ts:
                        marked_names.add(result)
                        attendance_history.appendleft((result, ts))

        # Clean up marked names for disappeared faces (optional)
        alive_names = {n for _, (_, n, _, _) in tracked_faces.items() if n}
        marked_names = marked_names & alive_names
        
        # Draw tracked faces with smooth rendering (no jitter)
        annotated = detector.draw_tracked_faces(annotated, tracked_faces)

        # Draw attendance bar on left
        annotated = draw_attendance_bar(annotated, attendance_history)
        
        # Display frame
        cv2.imshow("Overwatch - Attendance", annotated)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cam.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
