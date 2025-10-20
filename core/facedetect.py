# core/facedetect.py
import cv2
import mediapipe as mp

class FaceDetector:
    """
    FaceDetector uses MediaPipe to detect faces in frames.
    Returns bounding boxes for each detected face.
    """

    def __init__(self, min_detection_confidence=0.6):
        self.mp_face_detection = mp.solutions.face_detection
        self.detector = self.mp_face_detection.FaceDetection(min_detection_confidence)
        self.mp_draw = mp.solutions.drawing_utils

    def detect(self, frame, draw=False):
        """
        Detect faces in a frame.
        Args:
            frame: BGR image (as from OpenCV)
            draw: whether to draw rectangles on the frame for visualization
        Returns:
            A list of bounding boxes [(x, y, w, h), ...]
        """
        # Convert to RGB for MediaPipe
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.detector.process(rgb)

        faces = []
        h, w, _ = frame.shape

        if results.detections:
            for detection in results.detections:
                bboxC = detection.location_data.relative_bounding_box
                x, y, width, height = int(bboxC.xmin * w), int(bboxC.ymin * h), \
                                      int(bboxC.width * w), int(bboxC.height * h)
                # Clamp to frame bounds
                x, y = max(0, x), max(0, y)
                width = min(w - x, width)
                height = min(h - y, height)

                faces.append((x, y, width, height))

                if draw:
                    self.mp_draw.draw_detection(frame, detection)

        return faces
