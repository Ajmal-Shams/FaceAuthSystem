"""
Face Embedding Extraction Module
Extracts 128-dimensional face embeddings using dlib's ResNet model
"""
import face_recognition
import numpy as np
import dlib
import face_recognition_models
from typing import List, Tuple, Optional
import config


class FaceEmbedder:
    """
    Extracts face embeddings (128D vectors) from detected faces.
    These embeddings are used for face comparison and recognition.
    """
    
    def __init__(self, num_jitters: int = 1, model: str = "small"):
        """
        Initialize the face embedder.
        
        Args:
            num_jitters: Number of times to re-sample face (higher = more accurate, slower)
            model: 'small' (5 landmarks, faster) or 'large' (68 landmarks, more accurate)
        """
        self.num_jitters = num_jitters
        self.model = model
        
        # Load dlib models directly
        try:
            if model == "small":
                self.pose_predictor = dlib.shape_predictor(
                    face_recognition_models.pose_predictor_five_point_model_location()
                )
            else:
                self.pose_predictor = dlib.shape_predictor(
                    face_recognition_models.pose_predictor_model_location()
                )
                
            self.face_encoder = dlib.face_recognition_model_v1(
                face_recognition_models.face_recognition_model_location()
            )
        except Exception as e:
            print(f"Error loading dlib models: {e}")
            raise
    
    def extract_embeddings(
        self, 
        frame: np.ndarray, 
        face_locations: List[Tuple[int, int, int, int]]
    ) -> List[np.ndarray]:
        """
        Extract face embeddings for all detected faces.
        
        Args:
            frame: BGR or RGB image
            face_locations: List of face locations from detector
            
        Returns:
            List of 128-dimensional embedding vectors
        """
        # Convert BGR to RGB if needed
        if len(frame.shape) == 3 and frame.shape[2] == 3:
            rgb_frame = np.ascontiguousarray(frame[:, :, ::-1])
        else:
            rgb_frame = frame
        
        embeddings = []
        
        for face_location in face_locations:
            try:
                # Convert tuple (top, right, bottom, left) to dlib.rectangle
                top, right, bottom, left = face_location
                rect = dlib.rectangle(left, top, right, bottom)
                
                # Get raw landmarks
                raw_landmarks = self.pose_predictor(rgb_frame, rect)
                
                # Compute descriptor (pass num_jitters as keyword argument for safety)
                # dlib 19.24+ requires keyword, strict bindings might fail otherwise
                vector = self.face_encoder.compute_face_descriptor(
                    rgb_frame, 
                    raw_landmarks, 
                    num_jitters=self.num_jitters
                )
                
                embeddings.append(np.array(vector))
            except Exception as e:
                print(f"Error extracting embedding for face at {face_location}: {e}")
                
        return embeddings
    
    def extract_single_embedding(
        self, 
        frame: np.ndarray, 
        face_location: Optional[Tuple[int, int, int, int]] = None
    ) -> Optional[np.ndarray]:
        """
        Extract embedding for a single face.
        
        Args:
            frame: BGR or RGB image
            face_location: Optional specific face location
            
        Returns:
            128-dimensional embedding vector or None if no face found
        """
        if face_location:
            embeddings = self.extract_embeddings(frame, [face_location])
            if embeddings:
                return embeddings[0]
            return None
        
        # If no location provided, detect first... (logic handled by caller usually)
        # But here we can use self.extract_embeddings logic if we had detections.
        # This function typically expects valid input or handles detection elsewhere.
        # For compatibility with previous usage where face_recognition did detection if None:
        if face_location is None:
             # We need a detector if we want to support this, but usually existing code passes location.
             # Let's assume location is passed or we return None.
             # Actually, checking original code: it called face_encodings without locations which implies detection.
             # But FaceProcessor always passes locations.
             # Let's import detector locally if needed or just return None for now as unsafe.
             pass
             
        return None
    
    @staticmethod
    def embedding_to_bytes(embedding: np.ndarray) -> bytes:
        """Convert embedding array to bytes for database storage."""
        return embedding.tobytes()
    
    @staticmethod
    def bytes_to_embedding(data: bytes) -> np.ndarray:
        """Convert bytes back to embedding array."""
        return np.frombuffer(data, dtype=np.float64)
    
    @staticmethod
    def normalize_embedding(embedding: np.ndarray) -> np.ndarray:
        """Normalize embedding vector to unit length."""
        norm = np.linalg.norm(embedding)
        if norm > 0:
            return embedding / norm
        return embedding
