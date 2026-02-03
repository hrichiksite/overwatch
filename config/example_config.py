# config/settings.py
CONFIG = {
    "camera": {
        "source": 0,                     # 0 for USB cam or RTSP URL string
        "resolution": (1280, 720),       # width, height (use 1920x1080 if Pi5 can handle)
        "process_fps": 1,                # how many face-rec cycles per second
        "display_scale": 1.0
    },

    "compreface": {
        "base_url": "", # Base URL of your CompreFace instance
        "recog_api_key": "", # API key from your CompreFace Recognition Service
        "collection": "default_collection",
        "known_faces_dir": "./known_faces",
        "verify_api_key": "", # API key for CompreFace verification
        "identify_limit": 5,                   # how many candidates to return
        "identify_threshold": 0.90,            # 90% threshold to send to verify
        "verify_threshold": 0.85,               # threshold returned by verify to accept
        "max_workers": 4                       # max parallel threads for verify
    },

    "facedetect": {
        "min_detection_confidence": 0.5
    },

    "aruco": {
        "dictionary": "DICT_4X4_50"
    },

    "ui": {
        "sidebar_width": 360,
        "recent_limit": 5
    }
}

config = CONFIG
