import cv2
import threading
import time
import os
import numpy as np
import config

class CameraStream:
    def __init__(self):
        self.camera = None
        self.lock = threading.Lock()
        self.frame = None
        self.is_running = False
        self.thread = None
        self.last_access = 0
        
    def start(self):
        """Start the background camera thread."""
        if self.is_running:
            return
            
        self.is_running = True
        self.thread = threading.Thread(target=self._update, daemon=True)
        self.thread.start()
        print("Camera background stream started.")
        
    def stop(self):
        """Stop the background thread."""
        self.is_running = False
        if self.thread:
            self.thread.join()
        self.release()
            
    def release(self):
        if self.camera:
            self.camera.release()
            self.camera = None
            
    def _update(self):
        """Background thread loop."""
        while self.is_running:
            with self.lock:
                if self.camera is None or not self.camera.isOpened():
                    # Attempt to open camera
                    if os.name == 'nt':
                        self.camera = cv2.VideoCapture(config.CAMERA_SOURCE + cv2.CAP_DSHOW)
                    else:
                        self.camera = cv2.VideoCapture(config.CAMERA_SOURCE)
                        
                    if self.camera.isOpened():
                        self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
                        self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
                    else:
                        # Wait before retry
                        time.sleep(1.0)
                        continue
                        
                success, frame = self.camera.read()
                if success:
                    self.frame = frame
                else:
                    self.camera.release()
                    self.camera = None
                    time.sleep(0.5)
            
            # Cap FPS to avoid busy loop? VideoCapture.read() blocks already.
            # But if camera fails, we have sleep.
            
    def get_frame(self):
        """Return the latest frame."""
        with self.lock:
            if self.frame is not None:
                return self.frame.copy()
            return None
