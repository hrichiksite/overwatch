import requests
import base64
import cv2
import os
import random
import time
import logging

logger = logging.getLogger(__name__)

class FaceRecognizer:
    def __init__(self, config):
        comp_cfg = config["compreface"]
        self.base_url = comp_cfg["base_url"].rstrip("/")
        self.recognize_url = f"{self.base_url}/api/v1/recognition/recognize"
        self.verify_url = f"{self.base_url}/api/v1/verification/verify"
        self.recog_api_key = comp_cfg["recog_api_key"]
        self.verify_api_key = comp_cfg.get("verify_api_key")
        self.known_faces_dir = comp_cfg.get("known_faces_dir", "./known_faces")
        self.verify_threshold = comp_cfg.get("verify_threshold", 0.85)
    
        self.present_students = {}  # cache: name -> timestamp

    def recognize(self, frame, box):
        """
        Detects likely identity for a cropped face using CompreFace,
        verifies it, and marks attendance once per session.
        This version crops the face from a full frame using the provided box.
        """
        x, y, w, h = box
        if w < 50 or h < 50:
            # skip tiny detections (too far / noisy)
            return None

        # Crop & ensure region within frame bounds
        h_frame, w_frame, _ = frame.shape
        x, y = max(0, x), max(0, y)
        w = min(w, w_frame - x)
        h = min(h, h_frame - y)
        face = frame[y:y+h, x:x+w]

        return self.recognize_cropped(face)

    def recognize_cropped(self, face):
        """Recognize a face from a cropped face image (numpy array).
        Performs recognition + verification and returns the subject name if verified, else None.
        """
        h, w, _ = face.shape
        if w < 50 or h < 50:
            return None

        # Encode cropped face to base64
        _, buffer = cv2.imencode('.jpg', face)
        img_b64 = base64.b64encode(buffer).decode('utf-8')
        data = {"file": img_b64}

        try:
            headers = {
                "x-api-key": self.recog_api_key,
                "Content-Type": "application/json",
            }
            r = requests.post(self.recognize_url, json=data, headers=headers, timeout=10)
            r.raise_for_status()
            result = r.json()
            logger.debug("[FaceRecognizer] Recognition result: %s", result)
            if "result" not in result or not result["result"]:
                return None

            subjects = result["result"][0].get("subjects", [])
            if not subjects:
                return None

            top_subject = max(subjects, key=lambda s: s["similarity"])
            subject_name = top_subject["subject"]
            similarity = top_subject["similarity"]

            # Ignore low-confidence detections
            if similarity < 0.9:
                return None

            # If already marked present, skip further verification
            # Note: marking is handled by LocalDB in main loop

            # Verify against known reference image
            verified = self.verify_identity(face, subject_name)
            if verified:
                logger.info("[✔] Recognized and verified: %s (%.2f)", subject_name, similarity)
                return subject_name

        except requests.exceptions.RequestException as e:
            logger.error("[FaceRecognizer] HTTP error: %s", e, exc_info=True)
        except Exception as e:
            logger.exception("[FaceRecognizer] error: %s", e)



    def verify_identity(self, face_image, subject_name):
        """
        Verifies a detected face against one random known image of the subject.
        Returns True if verified above threshold.
        """
        subject_path = os.path.join(self.known_faces_dir, subject_name)
        if not os.path.isdir(subject_path):
            logger.warning("[Verify] No reference images for %s", subject_name)
            return False

        ref_imgs = [
            os.path.join(subject_path, f)
            for f in os.listdir(subject_path)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ]
        if not ref_imgs:
            logger.warning("[Verify] No images found for %s", subject_name)
            return False

        ref_img_path = random.choice(ref_imgs)
        ref_img = cv2.imread(ref_img_path)
        if ref_img is None:
            return False

        # Convert both to base64
        _, buffer_ref = cv2.imencode(".jpg", ref_img)
        _, buffer_face = cv2.imencode(".jpg", face_image)
        ref_b64 = base64.b64encode(buffer_ref).decode("utf-8")
        face_b64 = base64.b64encode(buffer_face).decode("utf-8")

        data = {"source_image": ref_b64, "target_image": face_b64}
        logger.info("[Verify] Verifying %s using %s", subject_name, ref_img_path)
        try:
            headers = {
                "x-api-key": self.verify_api_key,
                "Content-Type": "application/json",
            }
            r = requests.post(self.verify_url, json=data, headers=headers, timeout=10)
            r.raise_for_status()
            result = r.json()
            logger.debug("[Verify] Verification result: %s", result)
            confidence = result["result"][0]["face_matches"][0]["similarity"]
            if confidence >= self.verify_threshold:
                return True
            else:
                logger.info("[Verify] %s failed verification (%.2f)", subject_name, confidence)
        except requests.exceptions.RequestException as e:
            logger.error("[Verify] HTTP error: %s", e, exc_info=True)
        except Exception as e:
            logger.exception("[Verify] error: %s", e)

        return False
