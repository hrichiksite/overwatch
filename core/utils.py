# core/utils.py
import cv2

def crop_box(frame, box, pad=0.15):
    """Crop with some padding. box=(x,y,w,h)."""
    h, w = frame.shape[:2]
    x, y, bw, bh = box
    px = int(bw * pad)
    py = int(bh * pad)
    x1 = max(0, x - px)
    y1 = max(0, y - py)
    x2 = min(w, x + bw + px)
    y2 = min(h, y + bh + py)
    return frame[y1:y2, x1:x2]
