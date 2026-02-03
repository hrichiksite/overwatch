# init.py
from config.settings import CONFIG
from core.camera import Camera
from core.localdb import LocalDB
from core.facerecog import CompreFaceRecognizer
from core.facedetect import FaceDetector
from core.marker_detect import ArucoDetector

def initialize_system():
    print("[Init] Starting system initialization...")

    # Initialize modules
    camera = Camera(CONFIG["camera"])
    db = LocalDB(CONFIG["database"]["path"])
    detector = FaceDetector()
    recognizer = CompreFaceRecognizer(CONFIG["compreface"])
    aruco = ArucoDetector(CONFIG["aruco"]["dictionary"])

    print("[Init] All components initialized.")
    return camera, detector, recognizer, aruco, db
