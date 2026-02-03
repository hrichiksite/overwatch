# core/marker_detect.py
import cv2

class MarkerDetector:
    def __init__(self, aruco_dict_name="DICT_4X4_50"):
        self.aruco_dict = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, aruco_dict_name))
        self.aruco_params = cv2.aruco.DetectorParameters()
        self.detector = cv2.aruco.ArucoDetector(self.aruco_dict, self.aruco_params)
        self.qr_detector = cv2.QRCodeDetector()

    def detect_marker(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # ArUco
        corners, ids, _ = self.detector.detectMarkers(gray)
        if ids is not None and len(ids) > 0:
            return str(int(ids[0][0]))
        # QR fallback
        data, pts, _ = self.qr_detector.detectAndDecode(gray)
        if data:
            return data.strip()
        return None

    def draw_markers(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = self.detector.detectMarkers(gray)
        if ids is not None:
            cv2.aruco.drawDetectedMarkers(frame, corners, ids)
        return frame
