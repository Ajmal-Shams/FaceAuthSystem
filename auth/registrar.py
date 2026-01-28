"""
User Registration Module
Secure registration with duplicate prevention
"""
import os
import cv2
import numpy as np
from datetime import datetime
from typing import Tuple, Optional

from core.embedder import FaceEmbedder
from core.matcher import FaceMatcher
from core.detector import FaceDetector
from storage.database import db
from logging_system.audit import AuditLogger
import config


class UserRegistrar:
    """
    Handles secure user registration with strict duplicate prevention.
    Each registration attempt is validated against all existing embeddings.
    """
    
    def __init__(self):
        """Initialize registrar components."""
        self.detector = FaceDetector()
        self.embedder = FaceEmbedder(num_jitters=3)  # Higher accuracy for registration
        self.matcher = FaceMatcher()
        self.logger = AuditLogger()
    
    def register_user(
        self, 
        frame: np.ndarray, 
        name: str
    ) -> Tuple[bool, str, Optional[int]]:
        """
        Register a new authorized user.
        
        Args:
            frame: Image containing the user's face
            name: User's name
            
        Returns:
            Tuple of (success, message, user_id)
        """
        # Validate name
        if not name or not name.strip():
            return False, "Name cannot be empty", None
        
        name = name.strip()
        
        # Step 1: Detect face in frame
        face_locations = self.detector.detect_faces(frame)
        
        if not face_locations:
            return False, "No face detected in image", None
        
        if len(face_locations) > 1:
            return False, "Multiple faces detected. Please ensure only one face is visible", None
        
        # Step 2: Extract embedding
        face_location = face_locations[0]
        embedding = self.embedder.extract_single_embedding(frame, face_location)
        
        if embedding is None:
            return False, "Failed to extract face features", None
        
        # Step 3: Check for duplicates (CRITICAL)
        is_duplicate, match_name = self._check_duplicate(embedding)
        
        if is_duplicate:
            self.logger.log_registration_rejected(name, match_name)
            return False, f"User already registered as '{match_name}'", None
        
        # Step 4: Save face image
        image_filename = self._save_face_image(frame, face_location, name)
        
        if not image_filename:
            return False, "Failed to save face image", None
        
        # Step 5: Store in database
        embedding_bytes = FaceEmbedder.embedding_to_bytes(embedding)
        user_id = db.add_authorized_user(name, embedding_bytes, image_filename)
        
        # Step 6: Log success
        self.logger.log_registration_success(name, user_id)
        
        return True, f"Successfully registered {name}", user_id
    
    def _check_duplicate(self, embedding: np.ndarray) -> Tuple[bool, Optional[str]]:
        """
        Check if embedding matches any existing authorized user.
        Uses strict threshold for duplicate detection.
        
        Args:
            embedding: Face embedding to check
            
        Returns:
            Tuple of (is_duplicate, matched_name)
        """
        # Get all existing embeddings
        existing_users = db.get_all_embeddings()
        
        if not existing_users:
            return False, None
        
        # Convert to numpy arrays
        known_embeddings = []
        known_names = []
        
        for user_id, name, emb_bytes in existing_users:
            known_embedding = FaceEmbedder.bytes_to_embedding(emb_bytes)
            known_embeddings.append(known_embedding)
            known_names.append(name)
        
        # Check for duplicate with strict threshold
        is_duplicate, distance = self.matcher.check_duplicate(
            embedding, 
            known_embeddings,
            strict_threshold=config.REGISTRATION_THRESHOLD
        )
        
        if is_duplicate:
            # Find which name matched
            for known_emb, known_name in zip(known_embeddings, known_names):
                dist = self.matcher.euclidean_distance(embedding, known_emb)
                if dist <= config.REGISTRATION_THRESHOLD:
                    return True, known_name
        
        return False, None
    
    def _save_face_image(
        self, 
        frame: np.ndarray, 
        face_location: Tuple[int, int, int, int],
        name: str
    ) -> Optional[str]:
        """
        Save the face image to authorized images directory.
        
        Args:
            frame: Full frame
            face_location: Face bounding box
            name: User's name (for filename)
            
        Returns:
            Relative image path or None on failure
        """
        try:
            top, right, bottom, left = face_location
            
            # Add padding
            h, w = frame.shape[:2]
            padding = 30
            top = max(0, top - padding)
            bottom = min(h, bottom + padding)
            left = max(0, left - padding)
            right = min(w, right + padding)
            
            face_image = frame[top:bottom, left:right]
            
            # Generate filename
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            safe_name = "".join(c if c.isalnum() else "_" for c in name)
            filename = f"{safe_name}_{timestamp}.jpg"
            filepath = os.path.join(config.AUTHORIZED_IMAGES_DIR, filename)
            
            # Save image
            cv2.imwrite(filepath, face_image)
            
            return filename
            
        except Exception as e:
            print(f"Error saving face image: {e}")
            return None


class UnauthorizedCapture:
    """
    Handles storage of unauthorized face captures.
    All captures are stored separately from authorized users.
    """
    
    def __init__(self):
        """Initialize capture handler."""
        self.logger = AuditLogger()
        self._last_capture_time = {}
        self._capture_cooldown = 5.0  # seconds between captures of same face
    
    def capture_unauthorized_face(
        self, 
        frame: np.ndarray,
        face_location: Tuple[int, int, int, int],
        face_id: int,
        source_id: str = "default"
    ) -> Tuple[bool, Optional[int]]:
        """
        Capture and store an unauthorized face.
        
        Args:
            frame: Full frame
            face_location: Face bounding box
            face_id: Tracking ID of the face
            source_id: Source identifier (camera ID)
            
        Returns:
            Tuple of (success, capture_id)
        """
        # Check cooldown to avoid duplicate captures
        import time
        current_time = time.time()
        last_time = self._last_capture_time.get(face_id, 0)
        
        if current_time - last_time < self._capture_cooldown:
            return False, None
        
        try:
            top, right, bottom, left = face_location
            
            # Add padding
            h, w = frame.shape[:2]
            padding = 20
            top = max(0, top - padding)
            bottom = min(h, bottom + padding)
            left = max(0, left - padding)
            right = min(w, right + padding)
            
            face_image = frame[top:bottom, left:right]
            
            # Generate filename
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            filename = f"unauthorized_{timestamp}.jpg"
            filepath = os.path.join(config.UNAUTHORIZED_IMAGES_DIR, filename)
            
            # Save image
            cv2.imwrite(filepath, face_image)
            
            # Store in database
            capture_id = db.add_unauthorized_capture(filename, source_id)
            
            # Log event
            self.logger.log_unauthorized_detected(capture_id)
            
            # Update cooldown
            self._last_capture_time[face_id] = current_time
            
            return True, capture_id
            
        except Exception as e:
            print(f"Error capturing unauthorized face: {e}")
            return False, None
    
    def delete_capture(self, capture_id: int) -> bool:
        """
        Delete a single unauthorized capture.
        
        Args:
            capture_id: ID of capture to delete
            
        Returns:
            True if deleted successfully
        """
        capture = db.get_unauthorized_capture(capture_id)
        
        if not capture:
            return False
        
        # Delete file
        filepath = os.path.join(config.UNAUTHORIZED_IMAGES_DIR, capture['image_path'])
        if os.path.exists(filepath):
            os.remove(filepath)
        
        # Delete from database
        db.delete_unauthorized_capture(capture_id)
        
        # Log event
        self.logger.log_unauthorized_deleted(capture_id)
        
        return True
    
    def delete_all_captures(self) -> int:
        """
        Delete all unauthorized captures.
        
        Returns:
            Number of captures deleted
        """
        captures = db.get_all_unauthorized_captures(limit=10000)
        
        # Delete all files
        for capture in captures:
            filepath = os.path.join(config.UNAUTHORIZED_IMAGES_DIR, capture['image_path'])
            if os.path.exists(filepath):
                try:
                    os.remove(filepath)
                except Exception:
                    pass
        
        # Delete from database
        count = db.delete_all_unauthorized_captures()
        
        # Log event
        self.logger.log_unauthorized_all_deleted(count)
        
        return count
