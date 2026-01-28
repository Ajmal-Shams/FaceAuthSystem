"""
Face Tracking Module
Tracks faces across frames with unique session IDs
"""
import numpy as np
from typing import Dict, List, Tuple, Optional
from collections import OrderedDict
import config


class FaceTracker:
    """
    Tracks faces across video frames using IoU (Intersection over Union).
    Assigns unique session IDs to each face and maintains tracking state.
    """
    
    def __init__(self, iou_threshold: float = None, max_disappeared: int = None):
        """
        Initialize the face tracker.
        
        Args:
            iou_threshold: Minimum IoU for matching faces across frames
            max_disappeared: Frames before a face ID is removed
        """
        self.iou_threshold = iou_threshold or config.TRACKING_IOU_THRESHOLD
        self.max_disappeared = max_disappeared or config.MAX_DISAPPEARED_FRAMES
        
        self.next_id = 0
        self.tracked_faces: OrderedDict[int, dict] = OrderedDict()
        self.disappeared: Dict[int, int] = {}
    
    def _calculate_iou(
        self, 
        box1: Tuple[int, int, int, int], 
        box2: Tuple[int, int, int, int]
    ) -> float:
        """
        Calculate Intersection over Union between two bounding boxes.
        
        Args:
            box1: (top, right, bottom, left) format
            box2: (top, right, bottom, left) format
            
        Returns:
            IoU value between 0 and 1
        """
        top1, right1, bottom1, left1 = box1
        top2, right2, bottom2, left2 = box2
        
        # Calculate intersection
        inter_left = max(left1, left2)
        inter_top = max(top1, top2)
        inter_right = min(right1, right2)
        inter_bottom = min(bottom1, bottom2)
        
        if inter_right <= inter_left or inter_bottom <= inter_top:
            return 0.0
        
        inter_area = (inter_right - inter_left) * (inter_bottom - inter_top)
        
        # Calculate union
        area1 = (right1 - left1) * (bottom1 - top1)
        area2 = (right2 - left2) * (bottom2 - top2)
        union_area = area1 + area2 - inter_area
        
        return inter_area / union_area if union_area > 0 else 0.0
    
    def update(
        self, 
        face_locations: List[Tuple[int, int, int, int]],
        embeddings: List[np.ndarray] = None,
        classifications: List[dict] = None
    ) -> Dict[int, dict]:
        """
        Update tracker with new face detections.
        
        Args:
            face_locations: List of face bounding boxes
            embeddings: Optional corresponding embeddings
            classifications: Optional classification results
            
        Returns:
            Dictionary mapping face_id to face data
        """
        if not face_locations:
            # Mark all tracked faces as disappeared
            for face_id in list(self.disappeared.keys()):
                self.disappeared[face_id] += 1
                if self.disappeared[face_id] > self.max_disappeared:
                    self._deregister(face_id)
            return self.tracked_faces.copy()
        
        # If no existing tracked faces, register all
        if not self.tracked_faces:
            for i, location in enumerate(face_locations):
                embedding = embeddings[i] if embeddings and i < len(embeddings) else None
                classification = classifications[i] if classifications and i < len(classifications) else None
                self._register(location, embedding, classification)
            return self.tracked_faces.copy()
        
        # Match current faces to tracked faces using IoU
        tracked_ids = list(self.tracked_faces.keys())
        tracked_locations = [self.tracked_faces[fid]['location'] for fid in tracked_ids]
        
        # Calculate IoU matrix
        iou_matrix = np.zeros((len(tracked_locations), len(face_locations)))
        for i, tracked_loc in enumerate(tracked_locations):
            for j, new_loc in enumerate(face_locations):
                iou_matrix[i, j] = self._calculate_iou(tracked_loc, new_loc)
        
        # Match faces greedily
        matched_tracked = set()
        matched_new = set()
        
        while True:
            if iou_matrix.size == 0:
                break
            max_iou = iou_matrix.max()
            if max_iou < self.iou_threshold:
                break
            
            max_idx = np.unravel_index(iou_matrix.argmax(), iou_matrix.shape)
            tracked_idx, new_idx = max_idx
            
            if tracked_idx in matched_tracked or new_idx in matched_new:
                iou_matrix[tracked_idx, new_idx] = 0
                continue
            
            # Update matched face
            face_id = tracked_ids[tracked_idx]
            self.tracked_faces[face_id]['location'] = face_locations[new_idx]
            if embeddings and new_idx < len(embeddings):
                self.tracked_faces[face_id]['embedding'] = embeddings[new_idx]
            if classifications and new_idx < len(classifications):
                self.tracked_faces[face_id]['classification'] = classifications[new_idx]
            
            self.disappeared[face_id] = 0
            matched_tracked.add(tracked_idx)
            matched_new.add(new_idx)
            iou_matrix[tracked_idx, :] = 0
            iou_matrix[:, new_idx] = 0
        
        # Handle unmatched tracked faces
        for i, face_id in enumerate(tracked_ids):
            if i not in matched_tracked:
                self.disappeared[face_id] += 1
                if self.disappeared[face_id] > self.max_disappeared:
                    self._deregister(face_id)
        
        # Register new faces
        for j in range(len(face_locations)):
            if j not in matched_new:
                embedding = embeddings[j] if embeddings and j < len(embeddings) else None
                classification = classifications[j] if classifications and j < len(classifications) else None
                self._register(face_locations[j], embedding, classification)
        
        return self.tracked_faces.copy()
    
    def _register(
        self, 
        location: Tuple[int, int, int, int],
        embedding: np.ndarray = None,
        classification: dict = None
    ) -> int:
        """Register a new face with a unique ID."""
        face_id = self.next_id
        self.tracked_faces[face_id] = {
            'id': face_id,
            'location': location,
            'embedding': embedding,
            'classification': classification
        }
        self.disappeared[face_id] = 0
        self.next_id += 1
        return face_id
    
    def _deregister(self, face_id: int):
        """Remove a tracked face."""
        if face_id in self.tracked_faces:
            del self.tracked_faces[face_id]
        if face_id in self.disappeared:
            del self.disappeared[face_id]
    
    def get_face_by_id(self, face_id: int) -> Optional[dict]:
        """Get face data by ID."""
        return self.tracked_faces.get(face_id)
    
    def reset(self):
        """Reset the tracker."""
        self.tracked_faces.clear()
        self.disappeared.clear()
        self.next_id = 0
