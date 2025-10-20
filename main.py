# main.py
from init import initialize_system

def main():
    camera, detector, recognizer, aruco, db = initialize_system()

    try:
        while True:
            frame = camera.get_frame()
            if frame is None:
                continue

            # Face detection
            faces = detector.detect(frame)
            recognized = False

            for (x, y, w, h) in faces:
                face_crop = frame[y:y+h, x:x+w]
                result = recognizer.identify(face_crop)
                if result:
                    name, conf = result
                    db.mark_attendance(name, "face")
                    recognized = True
                    print(f"[OK] {name} recognized with {conf:.2f}")
                    break

            if not recognized:
                marker_id = aruco.detect(frame)
                if marker_id:
                    db.mark_attendance(marker_id, "aruco")
                    print(f"[OK] Fallback: ID {marker_id}")
                    
    except KeyboardInterrupt:
        camera.release()
        print("\n[System] Shutdown complete.")

if __name__ == "__main__":
    main()
