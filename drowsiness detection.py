 
import cv2
import os
import numpy as np
from pygame import mixer
import time
import threading
from collections import deque

# Initialize mixer for alarm
mixer.init()
sound = mixer.Sound('alarm.wav')

# Load cascade classifiers - use the original haar cascades from your project
try:
    face_cascade = cv2.CascadeClassifier('haar cascade files/haarcascade_frontalface_alt.xml')
    left_eye_cascade = cv2.CascadeClassifier('haar cascade files/haarcascade_lefteye_2splits.xml')
    right_eye_cascade = cv2.CascadeClassifier('haar cascade files/haarcascade_righteye_2splits.xml')
except:
    # Fallback to built-in cascades
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    left_eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
    right_eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')

# Camera setup
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
cap.set(cv2.CAP_PROP_FPS, 30)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

# State variables
closed_eyes_duration = 0
alarm_active = False
frame_count = 0

# Thresholds
CLOSED_EYES_THRESHOLD = 90   # ~3 seconds at 30 FPS
EAR_THRESHOLD = 0.22         # lower = more relaxed allowed before "closed"
BRIGHTNESS_THRESHOLD = 55    # lighting dependent; tune if needed

font = cv2.FONT_HERSHEY_SIMPLEX
path = os.getcwd()
thicc = 2

def get_eye_landmarks(eye_region):
    """Extract eye landmarks using improved detection"""
    if eye_region.size == 0:
        return None
    
    try:
        # Convert to grayscale if needed
        if len(eye_region.shape) == 3:
            eye_gray = cv2.cvtColor(eye_region, cv2.COLOR_BGR2GRAY)
        else:
            eye_gray = eye_region
        
        # Resize for better processing
        h, w = eye_gray.shape
        if h < 20 or w < 40:  # Too small
            return None
        
        eye_gray = cv2.resize(eye_gray, (100, 50))
        
        # Apply Gaussian blur to smooth the image
        blurred = cv2.GaussianBlur(eye_gray, (5, 5), 0)
        
        # Use adaptive threshold for better edge detection
        thresh = cv2.adaptiveThreshold(
            blurred, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV, 11, 2
        )
        
        # Apply morphological operations to clean up
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
        
        # Find contours
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if len(contours) == 0:
            # Fallback to simple method using image dimensions
            h, w = eye_gray.shape
            p1 = (5, h//2)                     # Left corner
            p4 = (w-5, h//2)                   # Right corner
            p2 = (w//4, 5)                     # Top left
            p3 = (3*w//4, 5)                   # Top right
            p6 = (w//4, h-5)                   # Bottom left
            p5 = (3*w//4, h-5)                 # Bottom right
            return [p1, p2, p3, p4, p5, p6]
        
        # Get the largest contour (should be the eye)
        largest_contour = max(contours, key=cv2.contourArea)
        
        # Get extreme points
        leftmost = tuple(largest_contour[largest_contour[:, :, 0].argmin()][0])
        rightmost = tuple(largest_contour[largest_contour[:, :, 0].argmax()][0])
        topmost = tuple(largest_contour[largest_contour[:, :, 1].argmin()][0])
        bottommost = tuple(largest_contour[largest_contour[:, :, 1].argmax()][0])
        
        # Calculate points based on contour
        p1 = leftmost                          # Left corner
        p4 = rightmost                         # Right corner
        
        # For vertical points, find points between left and right
        mid_x = (leftmost[0] + rightmost[0]) // 2
        quarter_x = (leftmost[0] + mid_x) // 2
        three_quarter_x = (mid_x + rightmost[0]) // 2
        
        p2 = (quarter_x, topmost[1])           # Top left
        p3 = (three_quarter_x, topmost[1])     # Top right
        p6 = (quarter_x, bottommost[1])        # Bottom left
        p5 = (three_quarter_x, bottommost[1])  # Bottom right
        
        return [p1, p2, p3, p4, p5, p6]
    except:
        return None

def calculate_ear(landmarks):
    """Calculate Eye Aspect Ratio using the EAR formula"""
    if landmarks is None or len(landmarks) != 6:
        return 1.0
    
    try:
        p1, p2, p3, p4, p5, p6 = landmarks
        
        # Vertical distances: ||p2-p6|| + ||p3-p5||
        vertical_1 = np.linalg.norm(np.array(p2) - np.array(p6))
        vertical_2 = np.linalg.norm(np.array(p3) - np.array(p5))
        
        # Horizontal distance: 2*||p1-p4||
        horizontal = 2.0 * np.linalg.norm(np.array(p1) - np.array(p4))
        
        if horizontal == 0:
            return 1.0
        
        ear = (vertical_1 + vertical_2) / horizontal
        return ear
    except:
        return 1.0

def is_eye_closed_ear(eye_region):
    """Detect closed eye using Eye Aspect Ratio method"""
    landmarks = get_eye_landmarks(eye_region)
    if landmarks is None:
        return False
    
    ear = calculate_ear(landmarks)
    return ear < EAR_THRESHOLD

def play_alarm_thread():
    """Play alarm in background thread"""
    try:
        sound.play()
    except:
        pass

# Main loop
while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    frame_count += 1
    frame = cv2.flip(frame, 1)  # Mirror the frame
    height, width = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # Detect faces
    faces = face_cascade.detectMultiScale(gray, 1.2, 5, minSize=(120, 120))
    
    both_eyes_closed = False
    left_eye_region = None
    right_eye_region = None
    
    # Draw info background
    cv2.rectangle(frame, (0, height - 80), (width, height), (20, 20, 20), -1)
    cv2.rectangle(frame, (0, 0), (400, 80), (20, 20, 20), -1)
    
    # Process each detected face
    for (x, y, w, h) in faces:
        roi_gray = gray[y:y+h, x:x+w]
        roi_color = frame[y:y+h, x:x+w]
        
        # Draw face rectangle
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        
        # Detect left and right eyes separately
        left_eyes = left_eye_cascade.detectMultiScale(roi_gray, 1.1, 5, minSize=(20, 20))
        right_eyes = right_eye_cascade.detectMultiScale(roi_gray, 1.1, 5, minSize=(20, 20))
        
        # Get the best left eye detection
        left_ear = 1.0
        if len(left_eyes) > 0:
            lx, ly, lw, lh = left_eyes[0]
            left_eye_region = roi_color[ly:ly+lh, lx:lx+lw]
            
            # EAR + landmarks
            left_closed_ear = is_eye_closed_ear(left_eye_region)
            landmarks = get_eye_landmarks(left_eye_region)
            left_ear = calculate_ear(landmarks)
            
            # Brightness fallback
            if len(left_eye_region.shape) == 3:
                eye_gray = cv2.cvtColor(left_eye_region, cv2.COLOR_BGR2GRAY)
            else:
                eye_gray = left_eye_region
            brightness = np.mean(eye_gray)
            left_closed_brightness = brightness < BRIGHTNESS_THRESHOLD
            
            # Eye is closed: primary EAR, fallback brightness
            if landmarks is not None:
                left_closed = left_closed_ear
            else:
                left_closed = left_closed_brightness
            
            # Draw left eye rectangle
            color = (0, 0, 255) if left_closed else (0, 255, 0)
            cv2.rectangle(roi_color, (lx, ly), (lx+lw, ly+lh), color, 3)
            cv2.putText(roi_color, f"L:{left_ear:.2f}", (lx, ly-5), font, 0.4, color, 1)
        else:
            left_closed = False
        
        # Get the best right eye detection
        right_ear = 1.0
        if len(right_eyes) > 0:
            rx, ry, rw, rh = right_eyes[0]
            right_eye_region = roi_color[ry:ry+rh, rx:rx+rw]
            
            # EAR + landmarks
            right_closed_ear = is_eye_closed_ear(right_eye_region)
            landmarks = get_eye_landmarks(right_eye_region)
            right_ear = calculate_ear(landmarks)
            
            # Brightness fallback
            if len(right_eye_region.shape) == 3:
                eye_gray = cv2.cvtColor(right_eye_region, cv2.COLOR_BGR2GRAY)
            else:
                eye_gray = right_eye_region
            brightness = np.mean(eye_gray)
            right_closed_brightness = brightness < BRIGHTNESS_THRESHOLD
            
            # Eye is closed: primary EAR, fallback brightness
            if landmarks is not None:
                right_closed = right_closed_ear
            else:
                right_closed = right_closed_brightness
            
            # Draw right eye rectangle
            color = (0, 0, 255) if right_closed else (0, 255, 0)
            cv2.rectangle(roi_color, (rx, ry), (rx+rw, ry+rh), color, 3)
            cv2.putText(roi_color, f"R:{right_ear:.2f}", (rx, ry-5), font, 0.4, color, 1)
        else:
            right_closed = False
        
        # Both eyes must be closed for drowsiness
        both_eyes_closed = left_closed and right_closed
        
        # Debug info with EAR values
        cv2.putText(
            frame,
            f"Left EAR: {left_ear:.3f} Right EAR: {right_ear:.3f}",
            (10, 50), font, 0.6, (255, 255, 255), 1
        )
        cv2.putText(
            frame,
            f"Closed: L:{left_closed} R:{right_closed}",
            (10, 70), font, 0.6, (255, 255, 255), 1
        )
        break  # Process only first face
    
    # Update closed eyes counter
    if both_eyes_closed and len(faces) > 0:
        closed_eyes_duration += 1
        status = "EYES CLOSED"
        status_color = (0, 0, 255)  # Red
    else:
        if closed_eyes_duration > 0:
            closed_eyes_duration = max(0, closed_eyes_duration - 2)
        status = "EYES OPEN"
        status_color = (0, 255, 0)  # Green
        alarm_active = False
        thicc = 2
    
    # Calculate elapsed time
    elapsed = closed_eyes_duration / 30.0  # Convert frames to seconds
    
    # Trigger alarm if threshold exceeded
    if closed_eyes_duration >= CLOSED_EYES_THRESHOLD:
        if not alarm_active:
            cv2.imwrite(os.path.join(path, 'drowsy_image.jpg'), frame)
            alarm_active = True
            threading.Thread(target=play_alarm_thread, daemon=True).start()
    
    # Draw status information
    cv2.putText(frame, f"Status: {status}", (10, 30), font, 1, status_color, 2)
    cv2.putText(frame, f"Duration: {elapsed:.1f}s", (10, 65), font, 0.8, status_color, 2)
    
    score = min(100, int((closed_eyes_duration / CLOSED_EYES_THRESHOLD) * 100))
    cv2.putText(frame, f"Drowsiness: {score}%", (width - 300, 30), font, 0.8, (0, 255, 255), 2)
    
    # Draw action bar at bottom
    bar_width = int((score / 100) * (width - 20))
    cv2.rectangle(frame, (10, height - 30), (10 + bar_width, height - 10), (0, 255 - score*2, score*2), -1)
    cv2.rectangle(frame, (10, height - 30), (width - 10, height - 10), (200, 200, 200), 2)
    
    # Draw alarm visuals
    if alarm_active:
        if thicc < 20:
            thicc += 2
        else:
            thicc = 2
        cv2.rectangle(frame, (0, 0), (width, height), (0, 0, 255), thicc)
        cv2.putText(frame, "ALARM! WAKE UP!", (width//2 - 150, height//2), font, 2, (0, 0, 255), 3)
    
    # Display frame
    cv2.imshow('Advanced Drowsiness Detection System', frame)
    
    # Exit on 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()
mixer.quit()









