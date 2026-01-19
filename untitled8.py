import dlib
import cv2
import imutils
import numpy as np
from imutils import face_utils
from scipy.spatial import distance as dist
from google.colab.patches import cv2_imshow
from google.colab import output
from IPython.display import Audio, display
import matplotlib.pyplot as plt
import os

# -------------------- 1. EAR FUNCTION --------------------
def eye_aspect_ratio(eye):
    A = dist.euclidean(eye[1], eye[5])
    B = dist.euclidean(eye[2], eye[4])
    C = dist.euclidean(eye[0], eye[3])
    return (A + B) / (2.0 * C)

# -------------------- 2. SETUP --------------------
# Ensure the dlib shape predictor model is available and uncorrupted
print("Ensuring dlib shape predictor model is available...")
if os.path.exists("shape_predictor_68_face_landmarks.dat"):
    os.remove("shape_predictor_68_face_landmarks.dat") # Remove potentially corrupted file

# Download and extract the shape predictor model
!wget -q http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2 -O shape_predictor_68_face_landmarks.dat.bz2
!bzip2 -f -d shape_predictor_68_face_landmarks.dat.bz2
print("dlib shape predictor model prepared.")

detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")

EYE_AR_THRESH = 0.23
EYE_AR_CONSEC_FRAMES = 3

COUNTER = 0
alarm_triggered = False

cap = cv2.VideoCapture("paras.mp4")

last_alert_frame = None
last_normal_frame = None

# Graph data
ear_values = []
frame_numbers = []
frame_count = 0

print("Processing video... please wait.")

# -------------------- 3. PROCESS VIDEO --------------------
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = imutils.resize(frame, width=500)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    rects = detector(gray, 0)

    for rect in rects:
        shape = predictor(gray, rect)
        shape = face_utils.shape_to_np(shape)

        leftEye = shape[42:48]
        rightEye = shape[36:42]
        ear = (eye_aspect_ratio(leftEye) + eye_aspect_ratio(rightEye)) / 2.0

        # Store EAR for graph
        frame_count += 1
        ear_values.append(ear)
        frame_numbers.append(frame_count)

        if ear < EYE_AR_THRESH:
            COUNTER += 1

            if COUNTER >= EYE_AR_CONSEC_FRAMES:
                cv2.putText(frame, "DROWSINESS ALERT!", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                cv2.putText(frame, f"EAR: {ear:.2f}", (350, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

                for (x, y) in shape:
                    cv2.circle(frame, (x, y), 2, (0, 255, 0), -1)

                last_alert_frame = frame.copy()
                alarm_triggered = True
        else:
            COUNTER = 0
            cv2.putText(frame, "NO DROWSINESS DETECTED", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(frame, f"EAR: {ear:.2f}", (350, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            last_normal_frame = frame.copy()

cap.release()
output.clear()

# -------------------- 4. FINAL IMAGE OUTPUT --------------------
if alarm_triggered:
    print("!!! DROWSINESS DETECTED !!!")
    cv2_imshow(last_alert_frame)

    framerate = 44100
    t = np.linspace(0, 1, framerate)
    data = np.sin(2 * np.pi * 1000 * t)
    display(Audio(data, rate=framerate, autoplay=True))
else:
    print("No drowsiness detected in the video.")
    if last_normal_frame is not None:
        cv2_imshow(last_normal_frame)

# -------------------- 5. EAR GRAPH --------------------
plt.figure()
plt.plot(frame_numbers, ear_values)
plt.axhline(y=EYE_AR_THRESH)
plt.xlabel("Frame Number")
plt.ylabel("Eye Aspect Ratio (EAR)")
plt.title("EAR vs Time (Drowsiness Detection)")
plt.show()
