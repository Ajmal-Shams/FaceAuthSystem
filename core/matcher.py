"""
Face Matching Module
Compares face embeddings to find matches using Euclidean distance
"""
import numpy as np
from typing import List, Tuple, Optional
import config


class FaceMatcher:
    """
    Compares face embeddings to determine if faces match.
    Uses Euclidean distance with configurable threshold.
    """
    
    def __init__(self, threshold: float = None):
        """
        Initialize the face matcher.
        
        Args:
            threshold: Maximum distance for a match (lower = stricter)
        """
        self.threshold = threshold or config.RECOGNITION_THRESHOLD
    
    @staticmethod
    def euclidean_distance(embedding1: np.ndarray, embedding2: np.ndarray) -> float:
        """
        Calculate Euclidean distance between two embeddings.
        
        Args:
            embedding1: First face embedding
            embedding2: Second face embedding
            
        Returns:
            Distance value (0 = identical, higher = more different)
        """
        return np.linalg.norm(embedding1 - embedding2)
    
    def is_match(self, embedding1: np.ndarray, embedding2: np.ndarray) -> bool:
        """
        Check if two embeddings are from the same person.
        
        Args:
            embedding1: First face embedding
            embedding2: Second face embedding
            
        Returns:
            True if same person, False otherwise
        """
        distance = self.euclidean_distance(embedding1, embedding2)
        return distance <= self.threshold
    
    def find_match(
        self, 
        embedding: np.ndarray, 
        known_embeddings: List[np.ndarray],
        known_names: List[str]
    ) -> Tuple[Optional[str], float, int]:
        """
        Find the best match for an embedding among known faces.
        
        Args:
            embedding: Face embedding to match
            known_embeddings: List of known face embeddings
            known_names: Corresponding names for known embeddings
            
        Returns:
            Tuple of (matched_name, distance, index) or (None, distance, -1) if no match
        """
        if not known_embeddings:
            return None, float('inf'), -1
        
        # Calculate distances to all known faces
        distances = [
            self.euclidean_distance(embedding, known_emb) 
            for known_emb in known_embeddings
        ]
        
        # Find minimum distance
        min_idx = np.argmin(distances)
        min_distance = distances[min_idx]
        
        # Check if it's a match
        if min_distance <= self.threshold:
            return known_names[min_idx], min_distance, min_idx
        
        return None, min_distance, -1
    
    def find_all_matches(
        self, 
        embedding: np.ndarray, 
        known_embeddings: List[np.ndarray],
        known_names: List[str]
    ) -> List[Tuple[str, float, int]]:
        """
        Find all matches for an embedding (may return multiple matches).
        
        Args:
            embedding: Face embedding to match
            known_embeddings: List of known face embeddings
            known_names: Corresponding names for known embeddings
            
        Returns:
            List of (name, distance, index) tuples for all matches
        """
        matches = []
        
        for idx, known_emb in enumerate(known_embeddings):
            distance = self.euclidean_distance(embedding, known_emb)
            if distance <= self.threshold:
                matches.append((known_names[idx], distance, idx))
        
        # Sort by distance (best match first)
        matches.sort(key=lambda x: x[1])
        
        return matches
    
    def check_duplicate(
        self, 
        embedding: np.ndarray, 
        known_embeddings: List[np.ndarray],
        strict_threshold: float = None
    ) -> Tuple[bool, float]:
        """
        Check if an embedding is a duplicate of any known embedding.
        Uses stricter threshold for duplicate detection.
        
        Args:
            embedding: Face embedding to check
            known_embeddings: List of existing embeddings
            strict_threshold: Override threshold for stricter checking
            
        Returns:
            Tuple of (is_duplicate, best_distance)
        """
        threshold = strict_threshold or config.REGISTRATION_THRESHOLD
        
        if not known_embeddings:
            return False, float('inf')
        
        distances = [
            self.euclidean_distance(embedding, known_emb) 
            for known_emb in known_embeddings
        ]
        
        min_distance = min(distances)
        is_duplicate = min_distance <= threshold
        
        return is_duplicate, min_distance
    
    def get_confidence_score(self, distance: float) -> float:
        """
        Convert distance to confidence percentage.
        
        Args:
            distance: Euclidean distance between embeddings
            
        Returns:
            Confidence score (0-100%)
        """
        # Map distance to confidence (0 distance = 100% confidence)
        # Using threshold as reference point (50% confidence at threshold)
        if distance <= 0:
            return 100.0
        
        confidence = max(0, (1 - distance / (self.threshold * 2)) * 100)
        return min(100.0, confidence)
