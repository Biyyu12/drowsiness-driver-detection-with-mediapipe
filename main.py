import cv2
import time
import mediapipe as mp
import numpy as np
import pygame
from utils.aspect_ratio_processor import AspectRatioProcessor
from utils.bbox_processor import BoundingBoxProcessor

# --- INISIALISASI ---
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

pygame.mixer.init()
sound_drowsy = pygame.mixer.Sound("data/sound/beep.wav")  
sound_microsleep = pygame.mixer.Sound("data/sound/alarm.mp3")

LEFT_EYE_INDICES = [362, 263, 387, 386, 385, 384, 398, 381, 380, 374, 373]
RIGHT_EYE_INDICES = [33, 133, 160, 159, 158, 157, 173, 153, 145, 144, 163]
MOUTH_INDICES = [78, 308, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95]

EYE_PADDING = 5  
MOUTH_PADDING = 10

EAR_THRESH = 0.20
MAR_THRESH = 0.85

microsleep_active = False
eyes_open_timer = None
eyes_closed_timer = None
drowsy_active = False
drowsy_start_timer = None
is_alarm_playing = False

# --- STREAMING WEBCAM ---
cap = cv2.VideoCapture(0)

print("Memulai deteksi. Tekan 'q' untuk keluar.")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break

    shape = frame.shape
    h, w, _ = frame.shape
    
    bbox_processor = BoundingBoxProcessor(image_width=w, image_height=h)
    aspect_ratio_processor = AspectRatioProcessor(image_width=w, image_height=h)
    
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb_frame)

    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            
            left_eye_lms = [face_landmarks.landmark[i] for i in LEFT_EYE_INDICES]
            right_eye_lms = [face_landmarks.landmark[i] for i in RIGHT_EYE_INDICES]
            mouth_lms = [face_landmarks.landmark[i] for i in MOUTH_INDICES]

            left_eye_ratio = aspect_ratio_processor.get_aspect_ratio(left_eye_lms)
            right_eye_ratio = aspect_ratio_processor.get_aspect_ratio(right_eye_lms)
            mouth_ratio = aspect_ratio_processor.get_aspect_ratio(mouth_lms)

            ear = (left_eye_ratio + right_eye_ratio) / 2.0

            current_time = time.time()

            if mouth_ratio > MAR_THRESH and ear < EAR_THRESH:
                if not drowsy_active:
                    drowsy_active = True
                    drowsy_start_timer = current_time
                    sound_drowsy.play()

            if drowsy_active:
                if current_time - drowsy_start_timer <= 5.0:
                    cv2.putText(frame, "DROWSY DRIVER DETECTED", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                    
                else:
                    drowsy_active = False

            if ear < EAR_THRESH:
                    eyes_open_timer = None
                    if eyes_closed_timer is None:
                        eyes_closed_timer = current_time
                    if current_time - eyes_closed_timer > 1.5:
                        microsleep_active = True
            else:
                eyes_closed_timer = None
                if microsleep_active:
                    if eyes_open_timer is None:
                        eyes_open_timer = current_time
                    if current_time - eyes_open_timer > 1.0:
                        microsleep_active = False
            
            if microsleep_active:
                cv2.putText(frame, "MICROSLEEP DETECTED", (50, 150), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

                if not is_alarm_playing:
                    sound_microsleep.play(loops=-1)  
                    is_alarm_playing = True
            else:
                if is_alarm_playing:
                    sound_microsleep.stop()
                    is_alarm_playing = False
                
            lx_min, ly_min, lx_max, ly_max = bbox_processor.get_padded_bbox(left_eye_lms, EYE_PADDING)
            cv2.rectangle(frame, (lx_min, ly_min), (lx_max, ly_max), (0, 255, 0), 2)

            rx_min, ry_min, rx_max, ry_max = bbox_processor.get_padded_bbox(right_eye_lms, EYE_PADDING)
            cv2.rectangle(frame, (rx_min, ry_min), (rx_max, ry_max), (0, 255, 0), 2)

            mx_min, my_min, mx_max, my_max = bbox_processor.get_padded_bbox(mouth_lms, MOUTH_PADDING)
            cv2.rectangle(frame, (mx_min, my_min), (mx_max, my_max), (0, 0, 255), 2)

            # Untuk debugging: Tampilkan titik landmark
            # for lm in left_eye_lms + right_eye_lms + mouth_lms:
            #     cv2.circle(frame, (int(lm.x * w), int(lm.y * h)), 2, (255, 0, 0), -1)

            cv2.putText(frame, f"EAR (Mata): {ear:.2f}", (30, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(frame, f"MAR (Mulut): {mouth_ratio:.2f}", (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    cv2.imshow('frametest', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()