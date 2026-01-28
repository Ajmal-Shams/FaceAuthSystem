"""
Main Face Processing Pipeline
Orchestrates detection, embedding, matching, and classification
"""
import cv2
import numpy as np
from typing import List, Dict, Tuple, Optional
from datetime import datetime

from core.detector import FaceDetector
from core.embedder import FaceEmbedder
from core.matcher import FaceMatcher
from core.tracker import FaceTracker
import config
import dlib


class FaceProcessor:
    """
    Main processing pipeline for multi-face detection and recognition.
    Each face is processed independently, maintaining strict separation.
    """
    
    def __init__(self):
        """Initialize all processing components."""
        self.detector = FaceDetector()
        self.embedder = FaceEmbedder(model='large')
        self.matcher = FaceMatcher()
        self.tracker = FaceTracker()
        
        # Known faces database (loaded from storage)
        self.known_embeddings: List[np.ndarray] = []
        self.known_names: List[str] = []
        self.known_ids: List[int] = []
        
        # Processing statistics
        self.frame_count = 0
        self.last_process_time = 0
    
    def load_authorized_users(self, users: List[dict]):
        """
        Load authorized users into memory for recognition.
        
        Args:
            users: List of user dicts with 'id', 'name', 'embedding' keys
        """
        self.known_embeddings.clear()
        self.known_names.clear()
        self.known_ids.clear()
        
        for user in users:
            embedding = user.get('embedding')
            if embedding is not None:
                if isinstance(embedding, bytes):
                    embedding = FaceEmbedder.bytes_to_embedding(embedding)
                self.known_embeddings.append(embedding)
                self.known_names.append(user['name'])
                self.known_ids.append(user['id'])
    
    def process_frame(self, frame: np.ndarray) -> Dict[str, any]:
        """
        Process a single frame and classify all detected faces.
        
        Args:
            frame: BGR image from camera/video
            
        Returns:
            Dictionary containing:
                - faces: List of processed face data
                - authorized_count: Number of authorized faces
                - unauthorized_count: Number of unauthorized faces
                - frame: Annotated frame for display
        """
        start_time = cv2.getTickCount()
        self.frame_count += 1
        
        # Step 1: Detect all faces
        # Downscale for faster detection
        scale_factor = 0.5
        small_frame = cv2.resize(frame, (0, 0), fx=scale_factor, fy=scale_factor)
        
        # Detect on small frame
        small_face_locations = self.detector.detect_faces(small_frame)
        
        # Scale back up
        face_locations = []
        for location in small_face_locations:
            top, right, bottom, left = location
            face_locations.append((
                int(top / scale_factor),
                int(right / scale_factor),
                int(bottom / scale_factor),
                int(left / scale_factor)
            ))
            
        if not face_locations:
            self.tracker.update([])
            return {
                'faces': [],
                'authorized_count': 0,
                'unauthorized_count': 0,
                'frame': frame,
                'process_time': 0
            }
        
        # Step 2: Extract embeddings for all faces (independently)
        embeddings = self.embedder.extract_embeddings(frame, face_locations)
        
        # Step 3: Classify each face independently
        classifications = []
        for i, embedding in enumerate(embeddings):
            classification = self._classify_face(embedding)
            classifications.append(classification)
        
        # Step 4: Update tracker
        tracked_faces = self.tracker.update(face_locations, embeddings, classifications)
        
        # Step 5: Build result
        faces = []
        authorized_count = 0
        unauthorized_count = 0
        
        for face_id, face_data in tracked_faces.items():
            face_info = {
                'id': face_id,
                'location': face_data['location'],
                'classification': face_data.get('classification', {}),
                'embedding': face_data.get('embedding')
            }
            
            if face_info['classification'].get('is_authorized', False):
                authorized_count += 1
            else:
                unauthorized_count += 1
            
            faces.append(face_info)
        
        # Calculate processing time
        end_time = cv2.getTickCount()
        self.last_process_time = (end_time - start_time) / cv2.getTickFrequency() * 1000
        
        # Annotate frame
        annotated_frame = self._annotate_frame(frame.copy(), faces)
        
        return {
            'faces': faces,
            'authorized_count': authorized_count,
            'unauthorized_count': unauthorized_count,
            'frame': annotated_frame,
            'process_time': self.last_process_time
        }
    
    def _classify_face(self, embedding: np.ndarray) -> dict:
        """
        Classify a single face as authorized or unauthorized.
        
        Args:
            embedding: Face embedding to classify
            
        Returns:
            Classification result dict
        """
        if not self.known_embeddings:
            return {
                'is_authorized': False,
                'name': None,
                'user_id': None,
                'confidence': 0,
                'distance': float('inf')
            }
        
        name, distance, idx = self.matcher.find_match(
            embedding,
            self.known_embeddings,
            self.known_names
        )
        
        if name is not None:
            return {
                'is_authorized': True,
                'name': name,
                'user_id': self.known_ids[idx],
                'confidence': self.matcher.get_confidence_score(distance),
                'distance': distance
            }
        else:
            return {
                'is_authorized': False,
                'name': None,
                'user_id': None,
                'confidence': 0,
                'distance': distance
            }
    
    def _annotate_frame(self, frame: np.ndarray, faces: List[dict]) -> np.ndarray:
        """
        Draw bounding boxes and labels on frame.
        
        Args:
            frame: Frame to annotate
            faces: List of face data
            
        Returns:
            Annotated frame
        """
        for face in faces:
            top, right, bottom, left = face['location']
            classification = face.get('classification', {})
            
            if classification.get('is_authorized', False):
                # Green for authorized
                color = (0, 255, 0)
                name = classification.get('name', 'Unknown')
                confidence = classification.get('confidence', 0)
                label = f"{name} ({confidence:.1f}%)"
            else:
                # Red for unauthorized
                color = (0, 0, 255)
                label = f"Unauthorized #{face['id']}"
            
            # Draw bounding box
            cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
            
            # Draw label background
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
            cv2.rectangle(
                frame, 
                (left, top - label_size[1] - 10),
                (left + label_size[0] + 10, top),
                color, 
                cv2.FILLED
            )
            
            # Draw label text
            cv2.putText(
                frame, 
                label,
                (left + 5, top - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1
            )
        
        # Draw FPS
        fps_text = f"Process: {self.last_process_time:.1f}ms"
        cv2.putText(frame, fps_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        
        return frame
    
    def extract_face_image(
        self, 
        frame: np.ndarray, 
        location: Tuple[int, int, int, int],
        padding: int = 20
    ) -> np.ndarray:
        """
        Extract face image from frame with padding.
        
        Args:
            frame: Source frame
            location: Face bounding box (top, right, bottom, left)
            padding: Pixels to add around face
            
        Returns:
            Cropped face image
        """
        top, right, bottom, left = location
        
        # Add padding with bounds checking
        h, w = frame.shape[:2]
        top = max(0, top - padding)
        bottom = min(h, bottom + padding)
        left = max(0, left - padding)
        right = min(w, right + padding)
        
        return frame[top:bottom, left:right]
    
    def process_registration_frame(self, frame: np.ndarray) -> Dict[str, any]:
        """
        Process frame for registration view (show face mesh).
        
        Args:
            frame: Camera frame
            
        Returns:
            Dict with 'frame' (annotated) and 'clean_frame' (original)
        """
        # Downscale for faster detection
        scale_factor = 0.5
        small_frame = cv2.resize(frame, (0, 0), fx=scale_factor, fy=scale_factor)
        
        # Detect
        small_face_locations = self.detector.detect_faces(small_frame)
        
        if not small_face_locations:
            return {'frame': frame, 'clean_frame': frame, 'has_face': False}
        
        # Determine largest face
        largest_face_loc = None
        max_area = 0
        
        for loc in small_face_locations:
            top, right, bottom, left = loc
            area = (bottom - top) * (right - left)
            if area > max_area:
                max_area = area
                # Scale back up
                largest_face_loc = (
                    int(top / scale_factor),
                    int(right / scale_factor),
                    int(bottom / scale_factor),
                    int(left / scale_factor)
                )
        
        if not largest_face_loc:
            return {'frame': frame, 'clean_frame': frame, 'has_face': False}
            
        # Get landmarks for the largest face
        top, right, bottom, left = largest_face_loc
        
        # Clamp coordinates to frame bounds to prevent dlib crashes
        h, w = frame.shape[:2]
        top = max(0, min(h-1, top))
        bottom = max(0, min(h-1, bottom))
        left = max(0, min(w-1, left))
        right = max(0, min(w-1, right))
        
        # Convert to dlib rectangle
        rect = dlib.rectangle(left, top, right, bottom)
        
        # Convert frame to RGB for predictor and ensure contiguous memory
        rgb_frame = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        
        annotated_frame = frame.copy()
        
        try:
            # Predict landmarks
            shape = self.embedder.pose_predictor(rgb_frame, rect)
            
            # Draw mesh
            self._draw_landmarks(annotated_frame, shape)
            
            # Draw bounding box
            cv2.rectangle(annotated_frame, (left, top), (right, bottom), (0, 255, 255), 2)
            
            # RECOGNITION STEP
            # Extract embedding for this face
            # We can use the shape we just computed!
            # FaceEmbedder.extract_embeddings computes shape internally usually.
            # But we can call face_encoder directly if we have shape.
            # self.embedder.face_encoder is available.
            
            try:
                # Compute descriptor
                vector = self.embedder.face_encoder.compute_face_descriptor(rgb_frame, shape, num_jitters=1)
                embedding = np.array(vector)
                
                # Classify
                classification = self._classify_face(embedding)
                
                if classification['is_authorized']:
                    # Already registered
                    name = classification['name']
                    msg = f"Already Registered: {name}"
                    color = (0, 255, 0) # Green
                else:
                    msg = "Register This Face"
                    color = (0, 255, 255) # Yellow
                    
                # Draw Message
                cv2.putText(annotated_frame, msg, (left, top - 10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                           
            except Exception as e:
                print(f"Error in reg recognition: {e}")
                cv2.putText(annotated_frame, "Register This Face", (left, top - 10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        except Exception as e:
            print(f"Error drawing landmarks: {e}")
            
        return {
            'frame': annotated_frame, 
            'clean_frame': frame,
            'has_face': True,
            'face_location': largest_face_loc
        }

    def _draw_landmarks(self, frame: np.ndarray, shape):
        """Draw 68-point face landmarks."""
        for i in range(0, 68):
            p = shape.part(i)
            cv2.circle(frame, (p.x, p.y), 2, (0, 255, 0), -1)
    
    def reset_tracker(self):
        """Reset the face tracker (e.g., on camera change)."""
        self.tracker.reset()
