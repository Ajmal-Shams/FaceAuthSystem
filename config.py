"""
Configuration settings for Multi-Face Detection & Authorization System
"""
import os

# Base directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')

# Database settings
DATABASE_PATH = os.path.join(DATA_DIR, 'database.db')

# Image storage paths
AUTHORIZED_IMAGES_DIR = os.path.join(DATA_DIR, 'authorized')
UNAUTHORIZED_IMAGES_DIR = os.path.join(DATA_DIR, 'unauthorized')

# Face detection settings
DETECTION_MODEL = 'hog'  # 'hog' for CPU (faster), 'cnn' for GPU (more accurate)
DETECTION_UPSAMPLE = 1   # Number of times to upsample image (higher = more faces detected)

# Face recognition settings
RECOGNITION_THRESHOLD = 0.6      # Lower = stricter matching (default: 0.6)
REGISTRATION_THRESHOLD = 0.5     # Stricter threshold for duplicate prevention
EMBEDDING_DIMENSIONS = 128       # dlib face embedding size

# Face tracking settings
TRACKING_IOU_THRESHOLD = 0.3     # IoU threshold for face tracking
MAX_DISAPPEARED_FRAMES = 2       # Frames before face ID is removed

# Camera settings
CAMERA_SOURCE = 0                # 0 for default webcam, or path to video file
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
FPS = 30

# Flask settings
SECRET_KEY = 'your-secret-key-change-in-production'
DEBUG = True
HOST = '0.0.0.0'
PORT = 5000

# Logging settings
LOG_EVENTS = [
    'AUTHORIZED_DETECTED',
    'UNAUTHORIZED_DETECTED', 
    'REGISTRATION_SUCCESS',
    'REGISTRATION_REJECTED',
    'USER_DELETED',
    'UNAUTHORIZED_DELETED',
    'UNAUTHORIZED_ALL_DELETED',
    'SYSTEM_START',
    'SYSTEM_STOP'
]

# Ensure directories exist
os.makedirs(AUTHORIZED_IMAGES_DIR, exist_ok=True)
os.makedirs(UNAUTHORIZED_IMAGES_DIR, exist_ok=True)
