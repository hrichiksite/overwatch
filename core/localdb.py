import json
import os
import time
from datetime import datetime
import logging
from threading import Lock

logger = logging.getLogger(__name__)

class LocalDB:
    # Current date as DDMMYYYY
    current_date = time.strftime("%d%m%Y")
    # attendance db with date-wise records json"attendance_${current_date}.json"
    def __init__(self, filename=f"data/attendance_{current_date}.json"):
        self.filename = filename
        self.marked_present = set()  # Track who's already marked present
        self.lock = Lock()

        # Ensure file exists and is valid JSON (initialize if empty/corrupt)
        if not os.path.exists(filename):
            with open(filename, "w") as f:
                json.dump({}, f)
        else:
            # try to read and repair empty or corrupted file
            try:
                with open(filename, "r") as f:
                    json.load(f)
            except (json.JSONDecodeError, ValueError):
                logger.warning("Attendance file %s is empty/corrupt. Reinitializing.", filename)
                with open(filename, "w") as f:
                    json.dump({}, f)

    def mark_present(self, name):
        """Mark a person as present with timestamp. Only marks once per session.
        Uses a lock and atomic write (temp file + replace) to avoid corruption.
        Returns ISO timestamp string on success, False if already marked this session."""
        with self.lock:
            if name in self.marked_present:
                logger.info("[DB] %s already marked present this session.", name)
                return False

            # Read existing data, handle empty/corrupt files gracefully
            try:
                with open(self.filename, "r") as f:
                    try:
                        data = json.load(f)
                    except (json.JSONDecodeError, ValueError):
                        data = {}
            except FileNotFoundError:
                data = {}

            timestamp = datetime.now().isoformat()
            data[name] = {
                "status": "Present",
                "timestamp": timestamp
            }

            # Write atomically
            tmp = f"{self.filename}.tmp"
            with open(tmp, "w") as f:
                json.dump(data, f, indent=4)
            os.replace(tmp, self.filename)

            self.marked_present.add(name)
            logger.info("[DB] Marked %s as present at %s.", name, timestamp)
            return timestamp

