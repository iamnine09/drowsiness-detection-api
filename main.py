# import cv2
# import os
# import numpy as np
# from pygame import mixer
# import time
# import threading
# from collections import deque
# from fastapi import FastAPI, HTTPException
# from fastapi.responses import StreamingResponse
# from fastapi.middleware.cors import CORSMiddleware
# import asyncio
# import io
# from pydantic import BaseModel
# from typing import Optional

# # Environment variables
# PORT = int(os.getenv("PORT", 8000))
# HOST = os.getenv("HOST", "0.0.0.0")
# IS_CLOUD = os.getenv("IS_CLOUD", "false").lower() == "true"

# # Initialize FastAPI
# app = FastAPI(title="Drowsiness Detection API", version="1.0")

# # Add CORS middleware for React frontend
# app.add_middleware(
#     CORSMiddleware,
#     allow_origins=["*"],
#     allow_credentials=True,
#     allow_methods=["*"],
#     allow_headers=["*"],
# )

# # Initialize mixer for alarm
# mixer.init()
# try:
#     sound = mixer.Sound('alarm.wav')
# except:
#     print("Warning: alarm.wav not found")
#     sound = None

# # Load cascade classifiers
# try:
#     face_cascade = cv2.CascadeClassifier('haar cascade files/haarcascade_frontalface_alt.xml')
#     left_eye_cascade = cv2.CascadeClassifier('haar cascade files/haarcascade_lefteye_2splits.xml')
#     right_eye_cascade = cv2.CascadeClassifier('haar cascade files/haarcascade_righteye_2splits.xml')
# except:
#     # Fallback to built-in cascades
#     face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
#     left_eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
#     right_eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')

# # State variables
# class DetectionState:
#     def __init__(self):
#         self.cap = None
#         self.closed_eyes_duration = 0
#         self.alarm_active = False
#         self.frame_count = 0
#         self.is_monitoring = False
#         self.current_frame = None
#         self.lock = threading.Lock()
        
#         # Thresholds
#         self.CLOSED_EYES_THRESHOLD = 60   # ~2 seconds at 30 FPS
#         self.EAR_THRESHOLD = 0.22
#         self.BRIGHTNESS_THRESHOLD = 55
        
#         self.font = cv2.FONT_HERSHEY_SIMPLEX
#         self.path = os.getcwd()
#         self.thicc = 2

# state = DetectionState()

# # Models for API
# class MonitoringStatus(BaseModel):
#     is_monitoring: bool
#     drowsiness_score: int
#     closed_eyes_duration: float
#     alarm_active: bool
#     left_eye_closed: bool = False
#     right_eye_closed: bool = False

# class StartRequest(BaseModel):
#     camera_id: int = 0

# # Helper functions
# def get_eye_landmarks(eye_region):
#     """Extract eye landmarks using improved detection"""
#     if eye_region.size == 0:
#         return None
    
#     try:
#         if len(eye_region.shape) == 3:
#             eye_gray = cv2.cvtColor(eye_region, cv2.COLOR_BGR2GRAY)
#         else:
#             eye_gray = eye_region
        
#         h, w = eye_gray.shape
#         if h < 20 or w < 40:
#             return None
        
#         eye_gray = cv2.resize(eye_gray, (100, 50))
#         blurred = cv2.GaussianBlur(eye_gray, (5, 5), 0)
#         thresh = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2)
        
#         kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
#         thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
        
#         contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
#         if len(contours) == 0:
#             h, w = eye_gray.shape
#             p1 = (5, h//2)
#             p4 = (w-5, h//2)
#             p2 = (w//4, 5)
#             p3 = (3*w//4, 5)
#             p6 = (w//4, h-5)
#             p5 = (3*w//4, h-5)
#             return [p1, p2, p3, p4, p5, p6]
        
#         largest_contour = max(contours, key=cv2.contourArea)
        
#         leftmost = tuple(largest_contour[largest_contour[:, :, 0].argmin()][0])
#         rightmost = tuple(largest_contour[largest_contour[:, :, 0].argmax()][0])
#         topmost = tuple(largest_contour[largest_contour[:, :, 1].argmin()][0])
#         bottommost = tuple(largest_contour[largest_contour[:, :, 1].argmax()][0])
        
#         p1 = leftmost
#         p4 = rightmost
        
#         mid_x = (leftmost[0] + rightmost[0]) // 2
#         quarter_x = (leftmost[0] + mid_x) // 2
#         three_quarter_x = (mid_x + rightmost[0]) // 2
        
#         p2 = (quarter_x, topmost[1])
#         p3 = (three_quarter_x, topmost[1])
#         p6 = (quarter_x, bottommost[1])
#         p5 = (three_quarter_x, bottommost[1])
        
#         return [p1, p2, p3, p4, p5, p6]
#     except:
#         return None

# def calculate_ear(landmarks):
#     """Calculate Eye Aspect Ratio"""
#     if landmarks is None or len(landmarks) != 6:
#         return 1.0
    
#     try:
#         p1, p2, p3, p4, p5, p6 = landmarks
        
#         vertical_1 = np.linalg.norm(np.array(p2) - np.array(p6))
#         vertical_2 = np.linalg.norm(np.array(p3) - np.array(p5))
#         horizontal = 2.0 * np.linalg.norm(np.array(p1) - np.array(p4))
        
#         if horizontal == 0:
#             return 1.0
        
#         ear = (vertical_1 + vertical_2) / horizontal
#         return ear
#     except:
#         return 1.0

# def is_eye_closed_ear(eye_region):
#     """Detect closed eye using Eye Aspect Ratio"""
#     landmarks = get_eye_landmarks(eye_region)
#     if landmarks is None:
#         return False
    
#     ear = calculate_ear(landmarks)
#     return ear < state.EAR_THRESHOLD

# def play_alarm_thread():
#     """Play alarm in background thread"""
#     try:
#         if sound:
#             sound.play()
#     except:
#         pass

# def monitoring_loop():
#     """Main detection loop running in background"""
#     while state.is_monitoring:
#         try:
#             ret, frame = state.cap.read()
#             if not ret:
#                 continue
            
#             state.frame_count += 1
#             frame = cv2.flip(frame, 1)
#             height, width = frame.shape[:2]
#             gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
#             faces = face_cascade.detectMultiScale(gray, 1.2, 5, minSize=(120, 120))
            
#             both_eyes_closed = False
#             left_closed = False
#             right_closed = False
#             left_ear = 1.0
#             right_ear = 1.0
            
#             cv2.rectangle(frame, (0, height - 80), (width, height), (20, 20, 20), -1)
#             cv2.rectangle(frame, (0, 0), (400, 80), (20, 20, 20), -1)
            
#             for (x, y, w, h) in faces:
#                 roi_gray = gray[y:y+h, x:x+w]
#                 roi_color = frame[y:y+h, x:x+w]
                
#                 cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                
#                 left_eyes = left_eye_cascade.detectMultiScale(roi_gray, 1.1, 5, minSize=(20, 20))
#                 right_eyes = right_eye_cascade.detectMultiScale(roi_gray, 1.1, 5, minSize=(20, 20))
                
#                 if len(left_eyes) > 0:
#                     lx, ly, lw, lh = left_eyes[0]
#                     left_eye_region = roi_color[ly:ly+lh, lx:lx+lw]
#                     left_closed_ear = is_eye_closed_ear(left_eye_region)
#                     landmarks = get_eye_landmarks(left_eye_region)
#                     left_ear = calculate_ear(landmarks)
                    
#                     if len(left_eye_region.shape) == 3:
#                         eye_gray = cv2.cvtColor(left_eye_region, cv2.COLOR_BGR2GRAY)
#                     else:
#                         eye_gray = left_eye_region
#                     brightness = np.mean(eye_gray)
#                     left_closed_brightness = brightness < state.BRIGHTNESS_THRESHOLD
                    
#                     if landmarks is not None:
#                         left_closed = left_closed_ear
#                     else:
#                         left_closed = left_closed_brightness
                    
#                     color = (0, 0, 255) if left_closed else (0, 255, 0)
#                     cv2.rectangle(roi_color, (lx, ly), (lx+lw, ly+lh), color, 3)
#                     cv2.putText(roi_color, f"L:{left_ear:.2f}", (lx, ly-5), state.font, 0.4, color, 1)
#                 else:
#                     left_closed = False
                
#                 if len(right_eyes) > 0:
#                     rx, ry, rw, rh = right_eyes[0]
#                     right_eye_region = roi_color[ry:ry+rh, rx:rx+rw]
#                     right_closed_ear = is_eye_closed_ear(right_eye_region)
#                     landmarks = get_eye_landmarks(right_eye_region)
#                     right_ear = calculate_ear(landmarks)
                    
#                     if len(right_eye_region.shape) == 3:
#                         eye_gray = cv2.cvtColor(right_eye_region, cv2.COLOR_BGR2GRAY)
#                     else:
#                         eye_gray = right_eye_region
#                     brightness = np.mean(eye_gray)
#                     right_closed_brightness = brightness < state.BRIGHTNESS_THRESHOLD
                    
#                     if landmarks is not None:
#                         right_closed = right_closed_ear
#                     else:
#                         right_closed = right_closed_brightness
                    
#                     color = (0, 0, 255) if right_closed else (0, 255, 0)
#                     cv2.rectangle(roi_color, (rx, ry), (rx+rw, ry+rh), color, 3)
#                     cv2.putText(roi_color, f"R:{right_ear:.2f}", (rx, ry-5), state.font, 0.4, color, 1)
#                 else:
#                     right_closed = False
                
#                 both_eyes_closed = left_closed and right_closed
                
#                 cv2.putText(frame, f"Left EAR: {left_ear:.3f} Right EAR: {right_ear:.3f}", 
#                            (10, 50), state.font, 0.6, (255, 255, 255), 1)
#                 cv2.putText(frame, f"Closed: L:{left_closed} R:{right_closed}", 
#                            (10, 70), state.font, 0.6, (255, 255, 255), 1)
#                 break
            
#             # Update closed eyes counter
#             if both_eyes_closed and len(faces) > 0:
#                 state.closed_eyes_duration += 1
#                 status = "EYES CLOSED"
#                 status_color = (0, 0, 255)
#             else:
#                 if state.closed_eyes_duration > 0:
#                     state.closed_eyes_duration = max(0, state.closed_eyes_duration - 2)
#                 status = "EYES OPEN"
#                 status_color = (0, 255, 0)
#                 state.alarm_active = False
#                 state.thicc = 2
            
#             elapsed = state.closed_eyes_duration / 30.0
            
#             if state.closed_eyes_duration >= state.CLOSED_EYES_THRESHOLD:
#                 if not state.alarm_active:
#                     cv2.imwrite(os.path.join(state.path, 'drowsy_image.jpg'), frame)
#                     state.alarm_active = True
#                     threading.Thread(target=play_alarm_thread, daemon=True).start()
            
#             cv2.putText(frame, f"Status: {status}", (10, 30), state.font, 1, status_color, 2)
#             cv2.putText(frame, f"Duration: {elapsed:.1f}s", (10, 65), state.font, 0.8, status_color, 2)
            
#             score = min(100, int((state.closed_eyes_duration / state.CLOSED_EYES_THRESHOLD) * 100))
#             cv2.putText(frame, f"Drowsiness: {score}%", (width - 300, 30), state.font, 0.8, (0, 255, 255), 2)
            
#             bar_width = int((score / 100) * (width - 20))
#             cv2.rectangle(frame, (10, height - 30), (10 + bar_width, height - 10), (0, 255 - score*2, score*2), -1)
#             cv2.rectangle(frame, (10, height - 30), (width - 10, height - 10), (200, 200, 200), 2)
            
#             if state.alarm_active:
#                 if state.thicc < 20:
#                     state.thicc += 2
#                 else:
#                     state.thicc = 2
#                 cv2.rectangle(frame, (0, 0), (width, height), (0, 0, 255), state.thicc)
#                 cv2.putText(frame, "ALARM! WAKE UP!", (width//2 - 150, height//2), state.font, 2, (0, 0, 255), 3)
            
#             # Store current frame
#             with state.lock:
#                 state.current_frame = frame
#                 state.left_eye_closed = left_closed
#                 state.right_eye_closed = right_closed
            
#             time.sleep(0.01)  # Prevent CPU hogging
            
#         except Exception as e:
#             print(f"Error in monitoring loop: {e}")
#             continue

# def gen_frames():
#     """Generator for video stream"""
#     while state.is_monitoring:
#         with state.lock:
#             if state.current_frame is not None:
#                 frame = state.current_frame
#             else:
#                 continue
        
#         ret, buffer = cv2.imencode('.jpg', frame)
#         frame_bytes = buffer.tobytes()
        
#         yield (b'--frame\r\n'
#                b'Content-Type: image/jpeg\r\n'
#                b'Content-Length: ' + str(len(frame_bytes)).encode() + b'\r\n\r\n' + frame_bytes + b'\r\n')

# # API Endpoints

# @app.get("/")
# async def root():
#     return {"message": "Drowsiness Detection API", "version": "1.0"}

# @app.post("/start")
# async def start_monitoring(request: StartRequest):
#     try:
#         if state.is_monitoring:
#             return {"error": "Already monitoring"}
        
#         state.cap = cv2.VideoCapture(request.camera_id)
#         state.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
#         state.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
#         state.cap.set(cv2.CAP_PROP_FPS, 30)
#         state.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        
#         if not state.cap.isOpened():
#             return {"error": "Failed to open camera"}
        
#         state.is_monitoring = True
#         state.closed_eyes_duration = 0
#         state.alarm_active = False
        
#         # Start monitoring in background thread
#         thread = threading.Thread(target=monitoring_loop, daemon=True)
#         thread.start()
        
#         return {"status": "Monitoring started"}
#     except Exception as e:
#         return {"error": str(e)}

# @app.post("/stop")
# async def stop_monitoring():
#     try:
#         state.is_monitoring = False
#         if state.cap:
#             state.cap.release()
#         return {"status": "Monitoring stopped"}
#     except Exception as e:
#         return {"error": str(e)}

# @app.get("/status", response_model=MonitoringStatus)
# async def get_status():
#     drowsiness_score = min(100, int((state.closed_eyes_duration / state.CLOSED_EYES_THRESHOLD) * 100))
#     elapsed = state.closed_eyes_duration / 30.0
    
#     return MonitoringStatus(
#         is_monitoring=state.is_monitoring,
#         drowsiness_score=drowsiness_score,
#         closed_eyes_duration=elapsed,
#         alarm_active=state.alarm_active,
#         left_eye_closed=state.left_eye_closed,
#         right_eye_closed=state.right_eye_closed
#     )

# @app.get("/video_feed")
# async def video_feed():
#     return StreamingResponse(
#         gen_frames(),
#         media_type="multipart/x-mixed-replace; boundary=frame"
#     )

# @app.post("/reset-alarm")
# async def reset_alarm():
#     state.alarm_active = False
#     return {"status": "Alarm reset"}

# @app.get("/health")
# async def health_check():
#     return {"status": "healthy", "monitoring": state.is_monitoring}

# if __name__ == "__main__":
#     import uvicorn
#     uvicorn.run(app, host=HOST, port=PORT)


import cv2
import numpy as np
import os
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware

# ENV
PORT = int(os.getenv("PORT", 8000))
HOST = "0.0.0.0"

app = FastAPI(title="Drowsiness Detection API", version="2.0")

# CORS (IMPORTANT for Vercel)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # later restrict to your frontend URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load cascades
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)
eye_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_eye.xml"
)

EAR_THRESHOLD = 0.22


# -------------------------
# Helper functions
# -------------------------
def get_eye_landmarks(eye_region):
    if eye_region.size == 0:
        return None

    try:
        gray = cv2.cvtColor(eye_region, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (100, 50))

        _, thresh = cv2.threshold(gray, 70, 255, cv2.THRESH_BINARY_INV)

        contours, _ = cv2.findContours(
            thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        if len(contours) == 0:
            return None

        c = max(contours, key=cv2.contourArea)

        left = tuple(c[c[:, :, 0].argmin()][0])
        right = tuple(c[c[:, :, 0].argmax()][0])
        top = tuple(c[c[:, :, 1].argmin()][0])
        bottom = tuple(c[c[:, :, 1].argmax()][0])

        return [left, top, top, right, bottom, bottom]

    except:
        return None


def calculate_ear(landmarks):
    if landmarks is None:
        return 1.0

    try:
        p1, p2, p3, p4, p5, p6 = landmarks

        vertical = np.linalg.norm(np.array(p2) - np.array(p6))
        horizontal = np.linalg.norm(np.array(p1) - np.array(p4))

        if horizontal == 0:
            return 1.0

        return vertical / horizontal

    except:
        return 1.0


# -------------------------
# API
# -------------------------

@app.get("/")
def root():
    return {"message": "Drowsiness Detection API running"}


@app.post("/detect")
async def detect(file: UploadFile = File(...)):
    try:
        contents = await file.read()

        np_img = np.frombuffer(contents, np.uint8)
        frame = cv2.imdecode(np_img, cv2.IMREAD_COLOR)

        if frame is None:
            return {"error": "Invalid image"}

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        left_closed = False
        right_closed = False

        for (x, y, w, h) in faces:
            roi = frame[y:y + h, x:x + w]
            roi_gray = gray[y:y + h, x:x + w]

            eyes = eye_cascade.detectMultiScale(roi_gray)

            if len(eyes) >= 2:
                e1 = roi[eyes[0][1]:eyes[0][1]+eyes[0][3], eyes[0][0]:eyes[0][0]+eyes[0][2]]
                e2 = roi[eyes[1][1]:eyes[1][1]+eyes[1][3], eyes[1][0]:eyes[1][0]+eyes[1][2]]

                ear1 = calculate_ear(get_eye_landmarks(e1))
                ear2 = calculate_ear(get_eye_landmarks(e2))

                left_closed = ear1 < EAR_THRESHOLD
                right_closed = ear2 < EAR_THRESHOLD

            break  # only first face

        both_closed = left_closed and right_closed

        return {
            "left_eye_closed": left_closed,
            "right_eye_closed": right_closed,
            "drowsy": both_closed
        }

    except Exception as e:
        return {"error": str(e)}


@app.get("/health")
def health():
    return {"status": "healthy"}


# Run locally
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=HOST, port=PORT)
