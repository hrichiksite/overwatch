import json
import os
import time

class LocalDB:
    # Current date as DDMMYYYY
    current_date = time.strftime("%d%m%Y")
    # attendance db with date-wise records json"attendance_${current_date}.json"
    def __init__(self, filename=f"data/attendance_{current_date}.json"):
        self.filename = filename
        if not os.path.exists(filename):
            with open(filename, "w") as f:
                json.dump({}, f)

    def mark_present(self, name):
        with open(self.filename, "r") as f:
            data = json.load(f)
        data[name] = "Present"
        with open(self.filename, "w") as f:
            json.dump(data, f, indent=4)
        print(f"[DB] Marked {name} as present.")

