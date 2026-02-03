# Overwatch
Overwatch is a Python-based application designed to keep track of attendance via facial recognition. It utilizes various computer vision techniques to identify and verify individuals in real-time, making it a powerful tool for monitoring attendance in various settings, such as schools, offices, and events.

## Prerequisites
- Python 3.7 or higher
- OpenCV
- MediaPipe
- CompreFace Instance
- Other dependencies listed in `requirements.txt`

## How to use?
1. Clone the repository to your local machine.
2. Install the required dependencies using pip:
   ```
   pip install -r requirements.txt
   ```
3. Configure the application settings in `config/example_config.py`.
4. Rename `config/example_config.py` to `config/config.py` and modify it according to your needs.
5. Add known faces to the CompreFace instance. Refer to the CompreFace documentation for guidance.
6. Add the corresponding user IDs to the `known_faces` dictionary in `config/config.py`.
7. Make folders in `known_faces` with the names of the users and add at least one of their images there. This'd serve as authoritative final data for face verification.
8. Run the application:
   ```
   python main.py
   ```
9. The application will start capturing video from your webcam and will attempt to recognize faces in real-time. Attendance will be logged (in `data/attendance_<date>.json`) based on recognized faces for the day. Save the attendance data at the end of the session.

