# ui/ui.py
import cv2
import numpy as np
from datetime import datetime

class UI:
    def __init__(self, sidebar_width=300, recent_limit=5):
        self.sidebar_w = sidebar_width
        self.recent_limit = recent_limit
        self.recent = []  # list of tuples (name, roll, ts, source)

    def push_recent(self, name, roll, ts, source):
        self.recent.insert(0, (name, roll, ts, source))
        if len(self.recent) > self.recent_limit:
            self.recent = self.recent[:self.recent_limit]

    def render(self, frame, detections):
        """
        frame: BGR image
        detections: list of dicts with keys: box=(x,y,w,h), name (opt), verified(bool), conf (opt)
        returns annotated frame with right-hand sidebar
        """
        h, w = frame.shape[:2]
        # create canvas with extra sidebar
        canvas = np.zeros((h, w + self.sidebar_w, 3), dtype=np.uint8)
        canvas[:, :w] = frame.copy()

        # draw detections on left area (frame region)
        for d in detections:
            x, y, bw, bh = d["box"]
            name = d.get("name", "")
            verified = d.get("verified", False)
            conf = d.get("conf", None)
            color = (0, 255, 0) if verified else (0, 165, 255)
            cv2.rectangle(canvas, (x, y), (x + bw, y + bh), color, 2)
            label = name if name else ("%.2f" % conf if conf else "Face")
            cv2.putText(canvas, label, (x, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            if verified:
                # draw tick (small)
                cv2.putText(canvas, u"\u2713", (x + bw - 20, y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)

        # draw sidebar background
        sidebar_x = w
        cv2.rectangle(canvas, (sidebar_x, 0), (sidebar_x + self.sidebar_w, h), (30, 30, 30), -1)

        # title
        cv2.putText(canvas, "Recent Attendance", (sidebar_x + 12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
        # list entries (self-scrolling visually: we list top to bottom newest first)
        y0 = 60
        for idx, (name, roll, ts, source) in enumerate(self.recent):
            y = y0 + idx * 60
            cv2.putText(canvas, name, (sidebar_x + 12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220,220,220), 1)
            cv2.putText(canvas, roll, (sidebar_x + 12, y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180,180,180), 1)
            # formatted timestamp
            try:
                tstr = datetime.fromisoformat(ts).strftime("%H:%M:%S")
            except:
                tstr = ts
            cv2.putText(canvas, tstr, (sidebar_x + 12, y + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150,150,150), 1)

        return canvas
