# core/camera.py
import cv2
import time

class Camera:
    """
    Camera abstraction layer supporting USB, RTSP, and file sources.
    """

    def __init__(self, config):
        self.source = config["source"]
        self.resolution = config["resolution"]
        self.fps = config["fps"]
        self.save_debug = config.get("save_debug_frames", False)
        self.cap = None

    def open(self):
        self.cap = cv2.VideoCapture(self.source)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.resolution[0])
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.resolution[1])
        print(f"[Camera] Opened source: {self.source}")

    def get_frame(self):
        """
        Capture a frame every (1 / fps) seconds.
        Returns None if capture fails.
        """
        if not self.cap or not self.cap.isOpened():
            self.open()

        ret, frame = self.cap.read()
        if not ret:
            print("[Camera] Frame capture failed.")
            return None

        if self.save_debug:
            cv2.imwrite(f"debug_{int(time.time())}.jpg", frame)

        time.sleep(1 / self.fps)
        return frame

    def release(self):
        if self.cap:
            self.cap.release()
            print("[Camera] Released capture device.")
