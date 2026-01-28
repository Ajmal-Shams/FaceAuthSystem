"""
Multi-Face Detection Module
Handles detection of multiple faces in images/video frames using dlib/face_recognition
"""
import face_recognition
import numpy as np
from typing import List, Tuple, Optional
import config


class FaceDetector:
    """
    Detects multiple faces in images using HOG or CNN models.
    Returns face locations (bounding boxes) for each detected face.
    """
    
    def __init__(self, model: str = None, upsample: int = None):
        """
        Initialize the face detector.
        
        Args:
            model: Detection model ('hog' for CPU, 'cnn' for GPU)
            upsample: Number of times to upsample the image
        """
        self.model = model or config.DETECTION_MODEL
        self.upsample = upsample or config.DETECTION_UPSAMPLE
    
    def detect_faces(self, frame: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """
        Detect all faces in a frame.
        
        Args:
            frame: BGR image (OpenCV format) or RGB image
            
        Returns:
            List of face locations as (top, right, bottom, left) tuples
        """
        # Convert BGR to RGB if needed (OpenCV uses BGR)
        if len(frame.shape) == 3 and frame.shape[2] == 3:
            rgb_frame = np.ascontiguousarray(frame[:, :, ::-1])  # BGR to RGB
        else:
            rgb_frame = frame
        
        # Detect face locations
        face_locations = face_recognition.face_locations(
            rgb_frame, 
            number_of_times_to_upsample=self.upsample,
            model=self.model
        )
        
        return face_locations
    
    def detect_faces_with_landmarks(self, frame: np.ndarray) -> Tuple[List[Tuple], List[dict]]:
        """
        Detect faces and their facial landmarks.
        
        Args:
            frame: BGR or RGB image
            
        Returns:
            Tuple of (face_locations, face_landmarks)
        """
        if len(frame.shape) == 3 and frame.shape[2] == 3:
            rgb_frame = frame[:, :, ::-1]
        else:
            rgb_frame = frame
        
        face_locations = face_recognition.face_locations(
            rgb_frame,
            number_of_times_to_upsample=self.upsample,
            model=self.model
        )
        
        face_landmarks = face_recognition.face_landmarks(rgb_frame, face_locations)
        
        return face_locations, face_landmarks
    
    def get_face_count(self, frame: np.ndarray) -> int:
        """Get the number of faces detected in a frame."""
        return len(self.detect_faces(frame))
    
    @staticmethod
    def location_to_bbox(location: Tuple[int, int, int, int]) -> Tuple[int, int, int, int]:
        """
        Convert face_recognition location format to standard bbox format.
        
        Args:
            location: (top, right, bottom, left) format
            
        Returns:
            (x, y, width, height) format
        """
        top, right, bottom, left = location
        return (left, top, right - left, bottom - top)
    
    @staticmethod
    def bbox_to_location(bbox: Tuple[int, int, int, int]) -> Tuple[int, int, int, int]:
        """
        Convert standard bbox format to face_recognition location format.
        
        Args:
            bbox: (x, y, width, height) format
            
        Returns:
            (top, right, bottom, left) format
        """
        x, y, w, h = bbox
        return (y, x + w, y + h, x)
