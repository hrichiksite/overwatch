import cv2
import mediapipe as mp
import asyncio
from threading import Thread, Lock
from queue import Queue
import uuid
from collections import defaultdict
import time
import logging

logger = logging.getLogger(__name__)

class FaceTracker:
    """Tracks faces across frames with assigned IDs."""
    def __init__(self, max_distance=100, max_disappeared=30):
        self.tracked_faces = {}  # {face_id: {'centroid': (x, y), 'box': (x, y, w, h), 'age': int, 'name': str, 'last_recognized': float}}
        self.next_id = 0
        self.max_distance = max_distance  # Max distance to match faces
        self.max_disappeared = max_disappeared  # Frames before removing a face
        self.disappeared = defaultdict(int)
        self.lock = Lock()

    def get_centroid(self, box):
        """Calculate centroid of bounding box."""
        x, y, w, h = box
        cx = x + w // 2
        cy = y + h // 2
        return (cx, cy)

    def match_faces(self, current_boxes):
        """Match current detections to tracked faces."""
        with self.lock:
            if not current_boxes:
                # Mark all as disappeared
                for face_id in list(self.tracked_faces.keys()):
                    self.disappeared[face_id] += 1
                    if self.disappeared[face_id] > self.max_disappeared:
                        del self.tracked_faces[face_id]
                        del self.disappeared[face_id]
                return {}

            current_centroids = {i: self.get_centroid(box) for i, box in enumerate(current_boxes)}
            
            # Match existing faces to new detections
            matched = {}
            used_current = set()
            
            for face_id, face_data in list(self.tracked_faces.items()):
                old_centroid = face_data['centroid']
                best_match_idx = None
                best_distance = self.max_distance

                for idx, current_centroid in current_centroids.items():
                    if idx in used_current:
                        continue
                    distance = ((old_centroid[0] - current_centroid[0])**2 + 
                               (old_centroid[1] - current_centroid[1])**2)**0.5
                    
                    if distance < best_distance:
                        best_distance = distance
                        best_match_idx = idx

                if best_match_idx is not None:
                    # Update tracked face
                    box = current_boxes[best_match_idx]
                    self.tracked_faces[face_id]['centroid'] = current_centroids[best_match_idx]
                    self.tracked_faces[face_id]['box'] = box
                    self.tracked_faces[face_id]['age'] += 1
                    self.disappeared[face_id] = 0
                    matched[best_match_idx] = face_id
                    used_current.add(best_match_idx)
                else:
                    # Face disappeared
                    self.disappeared[face_id] += 1
                    if self.disappeared[face_id] > self.max_disappeared:
                        del self.tracked_faces[face_id]
                        del self.disappeared[face_id]

            # Register new faces
            for idx, box in enumerate(current_boxes):
                if idx not in used_current:
                    face_id = self.next_id
                    self.next_id += 1
                    self.tracked_faces[face_id] = {
                        'centroid': current_centroids[idx],
                        'box': box,
                        'age': 0,
                        'name': None,
                        'last_recognized': 0,
                        'queued': False,
                        'processing': False,
                        'last_attempt_time': 0
                    }
                    self.disappeared[face_id] = 0
                    matched[idx] = face_id

            return matched

    def get_tracked_faces(self):
        """Return dictionary of currently tracked faces with their IDs and boxes and name.
        Also includes queued/processing flags for UI indicators."""
        with self.lock:
            # return a shallow copy to avoid external mutation
            return {face_id: (data['box'], data['name'], data.get('queued', False), data.get('processing', False)) for face_id, data in self.tracked_faces.items()}

    def update_face_name(self, face_id, name):
        """Update the recognized name for a face."""
        with self.lock:
            if face_id in self.tracked_faces:
                self.tracked_faces[face_id]['name'] = name
                self.tracked_faces[face_id]['last_recognized'] = time.time()
                self.tracked_faces[face_id]['queued'] = False

    def set_queued(self, face_id, value=True):
        """Set/unset the queued flag for a face.
        Returns True if set, False if face not found."""
        with self.lock:
            if face_id in self.tracked_faces:
                self.tracked_faces[face_id]['queued'] = value
                if value:
                    self.tracked_faces[face_id]['last_attempt_time'] = time.time()
                return True
            return False

    def set_processing(self, face_id, value=True):
        """Set/unset the processing flag for a face."""
        with self.lock:
            if face_id in self.tracked_faces:
                self.tracked_faces[face_id]['processing'] = value
                return True
            return False

    def is_processing(self, face_id):
        with self.lock:
            return bool(self.tracked_faces.get(face_id, {}).get('processing', False))

    def record_attempt_time(self, face_id):
        """Record the last attempt time (thread-safe)."""
        with self.lock:
            if face_id in self.tracked_faces:
                self.tracked_faces[face_id]['last_attempt_time'] = time.time()
                return True
            return False

    def is_queued(self, face_id):
        with self.lock:
            return bool(self.tracked_faces.get(face_id, {}).get('queued', False))

    def can_attempt_recognition(self, face_id, debounce_seconds=4):
        """Return True if face is eligible for another recognition attempt:
           - face exists
           - currently not queued
           - not already recognized OR enough time since last attempt
        """
        with self.lock:
            if face_id not in self.tracked_faces:
                return False
            data = self.tracked_faces[face_id]
            if data.get('name'):
                return False
            if data.get('queued'):
                return False
            last = data.get('last_attempt_time', 0)
            return (time.time() - last) >= debounce_seconds


class FaceDetector:
    def __init__(self, min_detection_confidence=0.5):
        self.mp_face = mp.solutions.face_detection
        self.detector = self.mp_face.FaceDetection(min_detection_confidence)
        self.mp_draw = mp.solutions.drawing_utils
        self.tracker = FaceTracker()
        
        # Async detection setup
        self.detection_queue = Queue()
        self.result_queue = Queue()
        self.detection_thread = Thread(target=self._detection_worker, daemon=True)
        self.detection_thread.start()
        
        # Recognition queue for async processing
        self.recognition_queue = Queue()
        self.recognition_results = {}  # {face_id: name}
        self.recognition_thread = Thread(target=self._recognition_worker, daemon=True)
        self.recognition_thread.start()

    def _detection_worker(self):
        """Background worker for face detection."""
        while True:
            frame = self.detection_queue.get()
            if frame is None:
                break
            
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.detector.process(rgb)
            boxes = []

            if results.detections:
                for detection in results.detections:
                    bboxC = detection.location_data.relative_bounding_box
                    ih, iw, _ = frame.shape
                    x = int(bboxC.xmin * iw)
                    y = int(bboxC.ymin * ih)
                    w = int(bboxC.width * iw)
                    h = int(bboxC.height * ih)
                    boxes.append((x, y, w, h))

            self.result_queue.put(boxes)

    def _recognition_worker(self):
        """Background worker for face recognition (non-blocking). Receives cropped face images only."""
        while True:
            task = self.recognition_queue.get()
            if task is None:
                break
            
            face_id, face_image, recognizer = task
            # Mark as processing
            try:
                self.tracker.set_processing(face_id, True)
            except Exception:
                pass

            try:
                # recognizer has a method to accept cropped face images
                name = recognizer.recognize_cropped(face_image)
                # store result (consume later) and update tracker
                if name:
                    self.recognition_results[face_id] = name
                    self.tracker.update_face_name(face_id, name)
                else:
                    # no recognition; allow re-attempt later
                    self.tracker.set_queued(face_id, False)
                    self.tracker.record_attempt_time(face_id)
            except Exception as e:
                logger.exception("[Recognition Worker] Error: %s", e)
                # on error, allow reattempt later
                try:
                    self.tracker.set_queued(face_id, False)
                    self.tracker.record_attempt_time(face_id)
                except Exception:
                    pass
            finally:
                try:
                    self.tracker.set_processing(face_id, False)
                except Exception:
                    pass

    async def detect_async(self, frame):
        """Asynchronously detect faces and track them."""
        self.detection_queue.put(frame)
        
        # Wait for result asynchronously
        loop = asyncio.get_event_loop()
        boxes = await loop.run_in_executor(None, self.result_queue.get)
        
        # Track faces and assign IDs
        matched = self.tracker.match_faces(boxes)
        tracked = self.tracker.get_tracked_faces()
        
        return tracked, matched, frame

    def detect(self, frame):
        """Synchronous detection with tracking (for backward compatibility)."""
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.detector.process(rgb)
        boxes = []

        if results.detections:
            for detection in results.detections:
                bboxC = detection.location_data.relative_bounding_box
                ih, iw, _ = frame.shape
                x, y, w, h = int(bboxC.xmin * iw), int(bboxC.ymin * ih), int(bboxC.width * iw), int(bboxC.height * ih)
                boxes.append((x, y, w, h))
                self.mp_draw.draw_detection(frame, detection)

        # Track faces and assign IDs
        matched = self.tracker.match_faces(boxes)
        tracked = self.tracker.get_tracked_faces()
        
        return tracked, matched, frame

    def queue_recognition(self, face_id, frame, box, recognizer, margin=0.15):
        """Queue a face for asynchronous recognition (non-blocking).

        - Only sends a single cropped face image (with a small margin) to the recognizer.
        - Uses tracker's queued flag to avoid sending duplicates.
        """
        # Check eligibility & set queued atomically
        if not self.tracker.set_queued(face_id, True):
            return False

        # Crop with margin
        h_frame, w_frame, _ = frame.shape
        x, y, w, h = box
        pad = int(max(w, h) * margin)
        x1 = max(0, x - pad)
        y1 = max(0, y - pad)
        x2 = min(w_frame, x + w + pad)
        y2 = min(h_frame, y + h + pad)
        face_crop = frame[y1:y2, x1:x2].copy()

        # Put cropped image in queue (worker expects cropped images)
        self.recognition_queue.put((face_id, face_crop, recognizer))
        return True

    def get_recognition_result(self, face_id):
        """Get the recognition result for a face if available."""
        if face_id in self.recognition_results:
            result = self.recognition_results[face_id]
            del self.recognition_results[face_id]  # Consume result once
            # Clear queued flag on result
            try:
                self.tracker.set_queued(face_id, False)
            except Exception:
                pass
            return result
        return None

    def draw_tracked_faces(self, frame, tracked_faces):
        """Draw bounding boxes with face IDs on frame (smooth, non-jittery).
        If a face has a recognized name, show the name and hide the numeric ID.
        Also draws a small status indicator: queued / processing / recognized."""
        annotated = frame.copy()
        for face_id, (box, name, queued, processing) in tracked_faces.items():
            x, y, w, h = box
            # Draw bounding box
            cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 255, 0), 2)

            # Status indicator
            status_x = x + 10
            status_y = y + 10
            if name:
                # recognized: green
                cv2.circle(annotated, (status_x, status_y), 8, (0, 200, 0), -1)
            elif processing:
                # processing: orange
                cv2.circle(annotated, (status_x, status_y), 8, (0, 140, 255), -1)
                cv2.putText(annotated, "Recognizing", (x, y - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 140, 255), 1)
            elif queued:
                # queued: yellow
                cv2.circle(annotated, (status_x, status_y), 8, (0, 255, 255), -1)
                cv2.putText(annotated, "Queued", (x, y - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            else:
                # unknown: gray
                cv2.circle(annotated, (status_x, status_y), 6, (200, 200, 200), -1)

            if name:
                # Draw name if recognized (no numeric ID)
                cv2.putText(annotated, name, (x, y - 10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            else:
                # Draw temporary face ID when not yet recognized
                cv2.putText(annotated, f"ID: {face_id}", (x, y - 10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        
        return annotated
