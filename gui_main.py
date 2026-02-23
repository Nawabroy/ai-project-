
import sys
import os
import json
import cv2
import mediapipe as mp
import speech_recognition as sr
import pyttsx3
import threading
import numpy as np

from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                             QHBoxLayout, QLineEdit, QPushButton, QTextBrowser, 
                             QLabel, QFrame, QSplitter, QSizeGrip)
from PyQt6.QtCore import Qt, QUrl, pyqtSlot, QTimer, QThread, pyqtSignal, QPoint
from PyQt6.QtGui import QFont, QColor, QPalette, QIcon, QCursor, QImage, QPixmap
from PyQt6.QtWebEngineWidgets import QWebEngineView

# Add current directory to path
os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    from ai_handler import get_clara_response
except ImportError:
    print("Error: Could not import ai_handler.")
    sys.exit(1)

# --- WORKER THREADS ---

class AIWorker(QThread):
    finished = pyqtSignal(str, str) # response, emotion

    def __init__(self, message, history):
        super().__init__()
        self.message = message
        self.history = history

    def run(self):
        try:
            response, emotion = get_clara_response(self.message, self.history)
            self.finished.emit(response, emotion)
        except Exception as e:
            self.finished.emit(f"Error: {str(e)}", "confused")

class VoiceInputWorker(QThread):
    text_received = pyqtSignal(str)
    status_update = pyqtSignal(str)

    def run(self):
        r = sr.Recognizer()
        with sr.Microphone() as source:
            self.status_update.emit("Listening...")
            try:
                # Adjust for ambient noise
                r.adjust_for_ambient_noise(source, duration=0.5)
                audio = r.listen(source, timeout=5, phrase_time_limit=10)
                self.status_update.emit("Processing...")
                text = r.recognize_google(audio)
                self.text_received.emit(text)
            except sr.WaitTimeoutError:
                self.status_update.emit("No speech detected.")
            except sr.UnknownValueError:
                self.status_update.emit("Could not understand audio.")
            except Exception as e:
                self.status_update.emit(f"Error: {e}")
            finally:
                self.status_update.emit("")



import collections
import queue
import time
import random

# Try importing Ultralytics YOLO
try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except (ImportError, OSError, Exception) as e:
    YOLO_AVAILABLE = False
    print(f"YOLO not available (Error: {e}), strictly face tracking mode.")

class TTSWorker(QThread):
    def __init__(self):
        super().__init__()
        self.queue = queue.Queue()
        self.running = True
        self.engine = None

    def run(self):
        # Initialize engine in the thread to ensure thread affinity
        self.engine = pyttsx3.init()
        while self.running:
            try:
                text = self.queue.get(timeout=1)
                self.engine.say(text)
                self.engine.runAndWait()
                self.queue.task_done()
            except queue.Empty:
                continue
            except Exception as e:
                print(f"TTS Error: {e}")

    def speak(self, text):
        self.queue.put(text)

    def stop(self):
        self.running = False
        self.wait()

class GestureRecognizer:
    def __init__(self):
        self.history_x = collections.deque(maxlen=30)
        self.history_y = collections.deque(maxlen=30)
        self.cooldown = 0

    def update(self, x, y):
        if self.cooldown > 0:
            self.cooldown -= 1
            return None

        self.history_x.append(x)
        self.history_y.append(y)

        if len(self.history_x) < 20:
            return None

        # Check for Nod (Vertical oscillation)
        y_range = max(self.history_y) - min(self.history_y)
        x_range_during_nod = max(list(self.history_x)[-10:]) - min(list(self.history_x)[-10:])
        
        if y_range > 0.15 and x_range_during_nod < 0.1: # Significant Y movement, little X movement
            # Check for zero crossings (approximate by sign changes of derivative)
            y_vel = np.diff(list(self.history_y))
            zero_crossings = np.where(np.diff(np.sign(y_vel)))[0]
            if len(zero_crossings) >= 2:
                self.cooldown = 60 # 1.5s cooldown
                return "nod"

        # Check for Shake (Horizontal oscillation)
        x_range = max(self.history_x) - min(self.history_x)
        y_range_during_shake = max(list(self.history_y)[-10:]) - min(list(self.history_y)[-10:])
        
        if x_range > 0.15 and y_range_during_shake < 0.1:
            x_vel = np.diff(list(self.history_x))
            zero_crossings = np.where(np.diff(np.sign(x_vel)))[0]
            if len(zero_crossings) >= 2:
                self.cooldown = 60
                return "shake"

        return None

class CameraWorker(QThread):
    face_position = pyqtSignal(float, float) # x, y normalized
    gesture_detected = pyqtSignal(str) # "nod", "shake"
    activity_detected = pyqtSignal(str) # "reading", "phone", "gaming"
    frame_ready = pyqtSignal(QImage)

    def __init__(self):
        super().__init__()
        self.running = True
        self.use_mediapipe = False
        self.face_cascade = None
        self.gesture_recognizer = GestureRecognizer()
        self.yolo_model = None
        
        # YOLO Setup
        if YOLO_AVAILABLE:
            try:
                # Load lightweight model - will download if missing
                self.yolo_model = YOLO("yolov8n.pt") 
                print("YOLOv8n loaded successfully")
            except Exception as e:
                print(f"Failed to load YOLO: {e}")
                self.yolo_model = None

        # Face Tracking Setup
        try:
            self.mp_face_detection = mp.solutions.face_detection
            self.face_detection = self.mp_face_detection.FaceDetection(model_selection=0, min_detection_confidence=0.5)
            self.use_mediapipe = True
            print("Using MediaPipe for face tracking")
        except AttributeError:
            print("MediaPipe solutions not found (Python 3.13 issue?), falling back to OpenCV Haar Cascade")
            self.use_mediapipe = False
        except Exception as e:
            print(f"MediaPipe error: {e}, falling back to OpenCV")
            self.use_mediapipe = False
        
        # Initialize OpenCV fallback if needed
        if not self.use_mediapipe:
            try:
                # Use built-in haarcascade paths
                haarcascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
                self.face_cascade = cv2.CascadeClassifier(haarcascade_path)
                if self.face_cascade.empty():
                    print("Failed to load Haar Cascade xml")
            except Exception as e:
                print(f"Error initializing OpenCV cascade: {e}")
        
        self.frame_count = 0
        self.last_activity_time = 0

    def run(self):
        cap = cv2.VideoCapture(0)
        while self.running and cap.isOpened():
            success, image = cap.read()
            if not success:
                continue
            
            h, w, _ = image.shape
            live2d_x, live2d_y = 0, 0
            detected = False
            
            # 1. Face Tracking (Fast, every frame)
            if self.use_mediapipe:
                image.flags.writeable = False
                image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                results = self.face_detection.process(image_rgb)
                image.flags.writeable = True

                if results.detections:
                    for detection in results.detections:
                        bboxC = detection.location_data.relative_bounding_box
                        center_x = bboxC.xmin + bboxC.width / 2
                        center_y = bboxC.ymin + bboxC.height / 2
                        
                        live2d_x = (center_x - 0.5) * 2
                        live2d_y = -(center_y - 0.5) * 2
                        detected = True
                        break
            
            elif self.face_cascade:
                # OpenCV Fallback
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                faces = self.face_cascade.detectMultiScale(gray, 1.1, 4)
                
                if len(faces) > 0:
                    # Get largest face
                    (x, y, fw, fh) = max(faces, key=lambda f: f[2] * f[3])
                    
                    # Normalize center
                    center_x = (x + fw / 2) / w
                    center_y = (y + fh / 2) / h
                    
                    live2d_x = (center_x - 0.5) * 2
                    live2d_y = -(center_y - 0.5) * 2
                    detected = True

            if detected:
                # Emit position for tracking
                self.face_position.emit(live2d_x, live2d_y)
                
                # Check for gestures
                gesture = self.gesture_recognizer.update(live2d_x, live2d_y)
                if gesture:
                    self.gesture_detected.emit(gesture)

            # 2. Activity Detection (Slower, every 30 frames ~ 1 sec)
            self.frame_count += 1
            if self.yolo_model and self.frame_count % 30 == 0:
                self.detect_activity(image)

            QThread.msleep(30) # ~30 FPS

        cap.release()

    def stop(self):
        self.running = False
        self.wait()

    def detect_activity(self, image):
        try:
            results = self.yolo_model(image, verbose=False)
            detected_classes = []
            
            for r in results:
                for c in r.boxes.cls:
                    detected_classes.append(self.yolo_model.names[int(c)])
            
            detected_classes = set(detected_classes)
            
            activity = None
            if "book" in detected_classes:
                activity = "reading"
            elif "cell phone" in detected_classes:
                activity = "phone"
            elif "remote" in detected_classes or "game controller" in detected_classes: # standard coco classes
                activity = "gaming"
            # Laptop/Mouse might just mean working
            
            if activity:
                self.activity_detected.emit(activity)
                
        except Exception as e:
            print(f"YOLO detection error: {e}")

# --- MAIN APP ---

class DraggableWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.old_pos = None

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.old_pos = event.globalPosition().toPoint()

    def mouseMoveEvent(self, event):
        if self.old_pos:
            delta = event.globalPosition().toPoint() - self.old_pos
            self.move(self.pos() + delta)
            self.old_pos = event.globalPosition().toPoint()

    def mouseReleaseEvent(self, event):
        self.old_pos = None

class ClaraDesktopApp(DraggableWindow):
    def __init__(self):
        super().__init__()

        # Initialize TTS Worker immediately
        self.tts_worker = TTSWorker()
        self.tts_worker.start()
        
        self.setWindowTitle("Clara - AI Desktop Companion")
        self.resize(1000, 700)
        
        # Transparent and Frameless
        self.setWindowFlags(Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        
        # Main Layout
        central_widget = QWidget()
        central_widget.setStyleSheet("background-color: transparent;")
        self.setCentralWidget(central_widget)
        
        main_layout = QHBoxLayout(central_widget)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        # --- LEFT SIDE: FLOATING CHAT PANEL ---
        self.chat_container = QWidget()
        self.chat_container.setFixedWidth(350)
        self.chat_container.setStyleSheet("""
            QWidget { 
                background-color: rgba(255, 255, 255, 0.95); 
                border-radius: 20px; 
                border: 1px solid #e5e7eb;
            }
        """)
        
        chat_layout = QVBoxLayout(self.chat_container)
        chat_layout.setContentsMargins(15, 15, 15, 15)
        
        # Top Bar
        top_bar = QHBoxLayout()
        title_label = QLabel("Clara AI")
        title_label.setFont(QFont("Segoe UI", 12, QFont.Weight.Bold))
        title_label.setStyleSheet("color: #a855f7; border: none; background: transparent;")
        
        # Camera Toggle
        self.cam_btn = QPushButton("📷")
        self.cam_btn.setFixedSize(30, 30)
        self.cam_btn.setCheckable(True)
        self.cam_btn.clicked.connect(self.toggle_camera)
        self.cam_btn.setStyleSheet("""
            QPushButton { background-color: #e5e7eb; border-radius: 15px; border: none; font-size: 14px; }
            QPushButton:checked { background-color: #a855f7; color: white; }
        """)

        min_btn = QPushButton("_")
        min_btn.setFixedSize(30, 30)
        min_btn.clicked.connect(self.showMinimized)
        min_btn.setStyleSheet("QPushButton { background-color: #e5e7eb; color: #374151; border-radius: 15px; border: none; }")
        
        close_btn = QPushButton("×")
        close_btn.setFixedSize(30, 30)
        close_btn.clicked.connect(self.close)
        close_btn.setStyleSheet("QPushButton { background-color: #fee2e2; color: #ef4444; border-radius: 15px; border: none; font-size: 18px; }")

        top_bar.addWidget(title_label)
        top_bar.addStretch()
        top_bar.addWidget(self.cam_btn)
        top_bar.addWidget(min_btn)
        top_bar.addWidget(close_btn)
        chat_layout.addLayout(top_bar)

        # Chat History
        self.chat_display = QTextBrowser()
        self.chat_display.setOpenExternalLinks(True)
        self.chat_display.setStyleSheet("""
            QTextBrowser {
                background-color: #f9fafb;
                border-radius: 10px;
                border: none;
                padding: 10px;
            }
        """)
        
        self.append_message("Alexia", "I can see and hear you now! ✨ Click the camera 📷 to enable tracking.", "happy")
        chat_layout.addWidget(self.chat_display)

        # Input Area
        input_layout = QHBoxLayout()
        
        # Voice Button
        self.mic_btn = QPushButton("🎤")
        self.mic_btn.setFixedSize(40, 40)
        self.mic_btn.clicked.connect(self.start_voice_input)
        self.mic_btn.setStyleSheet("""
            QPushButton { background-color: #e5e7eb; border-radius: 20px; border: none; font-size: 16px; }
            QPushButton:hover { background-color: #d1d5db; }
        """)

        self.input_field = QLineEdit()
        self.input_field.setPlaceholderText("Chat or speak...")
        self.input_field.returnPressed.connect(self.send_message)
        self.input_field.setStyleSheet("""
            QLineEdit { border: 2px solid #e5e7eb; border-radius: 18px; padding: 8px 15px; background-color: white; }
            QLineEdit:focus { border: 2px solid #a855f7; }
        """)
        
        send_btn = QPushButton("➤")
        send_btn.setFixedSize(40, 40)
        send_btn.clicked.connect(self.send_message)
        send_btn.setStyleSheet("""
            QPushButton { background-color: #a855f7; color: white; border-radius: 20px; font-size: 16px; border: none; }
            QPushButton:hover { background-color: #9333ea; }
        """)

        input_layout.addWidget(self.mic_btn)
        input_layout.addWidget(self.input_field)
        input_layout.addWidget(send_btn)
        chat_layout.addLayout(input_layout)

        main_layout.addWidget(self.chat_container)

        # --- RIGHT SIDE: TRANSPARENT AVATAR ---
        avatar_container = QWidget()
        avatar_container.setStyleSheet("background: transparent;")
        avatar_layout = QVBoxLayout(avatar_container)
        avatar_layout.setContentsMargins(0, 0, 0, 0)

        try:
            self.webview = QWebEngineView()
            self.webview.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
            self.webview.setStyleSheet("background: transparent;")
            self.webview.page().setBackgroundColor(Qt.GlobalColor.transparent)
            
            html_path = os.path.abspath("avatar_view.html")
            url = QUrl.fromLocalFile(html_path)
            self.webview.setUrl(url)
            
            self.webview.settings().setAttribute(self.webview.settings().WebAttribute.LocalContentCanAccessRemoteUrls, True)
            self.webview.settings().setAttribute(self.webview.settings().WebAttribute.LocalContentCanAccessFileUrls, True)

            avatar_layout.addWidget(self.webview)
        except Exception as e:
            print(f"WebEngine Error: {e}")
            avatar_layout.addWidget(QLabel("Avatar Error"))
        
        main_layout.addWidget(avatar_container)
        main_layout.setStretch(0, 3) 
        main_layout.setStretch(1, 7)

        # State
        self.history = []
        
        self.camera_worker = None

    def toggle_camera(self):
        if self.cam_btn.isChecked():
            # Start Camera
            self.camera_worker = CameraWorker()
            self.camera_worker.face_position.connect(self.update_face_position)
            self.camera_worker.gesture_detected.connect(self.on_gesture_detected)
            self.camera_worker.start()
            self.cam_btn.setStyleSheet("QPushButton { background-color: #a855f7; color: white; border-radius: 15px; border: none; font-size: 14px; }")
        else:
            # Stop Camera
            if self.camera_worker:
                self.camera_worker.stop()
                self.camera_worker = None
            self.cam_btn.setStyleSheet("QPushButton { background-color: #e5e7eb; color: black; border-radius: 15px; border: none; font-size: 14px; }")

    def on_gesture_detected(self, gesture):
        if gesture == "nod":
            self.append_message("Alexia", "I see you nodding! We are on the same page. 😊", "happy")
        elif gesture == "shake":
             self.append_message("Alexia", "You're shaking your head? Do you disagree?", "confused")


    def update_face_position(self, x, y):
        # Dampening/Smoothing could be added here
        if hasattr(self, 'webview'):
            # x, y are -1 to 1.
            # Live2D expects ParamAngleX/Y roughly -30 to 30 for head, -1 to 1 for eyes
            js_code = f"""
                if (currentModel) {{
                    var core = currentModel.internalModel.coreModel;
                    core.setParameterValueById('ParamAngleX', {x * 30});
                    core.setParameterValueById('ParamAngleY', {y * 30});
                    core.setParameterValueById('ParamEyeBallX', {x});
                    core.setParameterValueById('ParamEyeBallY', {y});
                    core.setParameterValueById('ParamBodyAngleX', {x * 10});
                }}
            """
            self.webview.page().runJavaScript(js_code)

    def start_voice_input(self):
        self.mic_btn.setStyleSheet("background-color: #ef4444; color: white; border-radius: 20px; border: none;")
        self.mic_btn.setDisabled(True)
        self.input_field.setPlaceholderText("Listening...")
        
        self.voice_worker = VoiceInputWorker()
        self.voice_worker.text_received.connect(self.on_voice_text)
        self.voice_worker.status_update.connect(self.on_voice_status)
        self.voice_worker.finished.connect(lambda: self.mic_btn.setDisabled(False))
        self.voice_worker.start()

    def on_voice_status(self, status):
        if not status:
            self.mic_btn.setStyleSheet("QPushButton { background-color: #e5e7eb; border-radius: 20px; border: none; font-size: 16px; }")
            self.input_field.setPlaceholderText("Chat or speak...")
        else:
            self.input_field.setPlaceholderText(status)

    def on_voice_text(self, text):
        if text:
            self.input_field.setText(text)
            self.send_message()

    def append_message(self, sender, text, emotion=None):
        if sender == "User":
            color = "#1f2937"
            bg = "#e5e7eb"
            align = "right"
            sender_html = ""
        else:
            color = "#a855f7"
            bg = "#f3e8ff"
            align = "left"
            sender_html = f"<div style='font-size:10px; color:{color}; font-weight:bold; margin-bottom:2px;'>{sender}</div>"

        if sender == "Alexia" and emotion:
            self.set_avatar_emotion(emotion)
            # Use Worker for TTS
            self.tts_worker.speak(text)

        html = f"""
        <div style='width:100%; display:flex; justify-content:{align}; margin-bottom:8px;'>
            <div style='background-color:{bg}; padding:8px 12px; border-radius:12px; max-width:90%; box-shadow: 0 1px 2px rgba(0,0,0,0.05);'>
                {sender_html}
                <div style='color:#374151; font-size:13px;'>{text}</div>
            </div>
        </div>
        """
        self.chat_display.append(html)
        cursor = self.chat_display.textCursor()
        cursor.movePosition(cursor.MoveOperation.End)
        self.chat_display.setTextCursor(cursor)

    def send_message(self):
        text = self.input_field.text().strip()
        if not text:
            return

        self.input_field.setDisabled(True)
        self.append_message("User", text)
        self.input_field.clear()
        self.history.append({"role": "user", "content": text})

        self.worker = AIWorker(text, self.history)
        self.worker.finished.connect(self.on_ai_response)
        self.worker.start()

    def on_ai_response(self, response, emotion):
        self.input_field.setDisabled(False)
        self.input_field.setFocus()
        self.append_message("Alexia", response, emotion)
        self.history.append({"role": "assistant", "content": response})

    def set_avatar_emotion(self, emotion):
        if hasattr(self, 'webview'):
            js_code = f"setEmotion('{emotion}');"
            self.webview.page().runJavaScript(js_code)
    
    def closeEvent(self, event):
        if self.camera_worker:
            self.camera_worker.stop()
        event.accept()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    font = QFont("Segoe UI", 10)
    app.setFont(font)

    window = ClaraDesktopApp()
    window.show()

    sys.exit(app.exec())
