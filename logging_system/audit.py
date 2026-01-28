"""
Audit Logging Module
Comprehensive event logging system
"""
import json
import csv
import os
from datetime import datetime
from typing import List, Dict, Optional
from io import StringIO

from storage.database import db
import config


class AuditLogger:
    """
    Handles all audit logging for the face authorization system.
    Logs are timestamped, searchable, and exportable.
    """
    
    def __init__(self):
        """Initialize the audit logger."""
        pass
    
    # ==================== LOG EVENTS ====================
    
    def log_authorized_detected(self, user_name: str, user_id: int, confidence: float = None):
        """Log when an authorized face is detected."""
        description = f"Authorized user '{user_name}' (ID: {user_id}) detected"
        if confidence:
            description += f" with {confidence:.1f}% confidence"
        
        db.add_log(
            event_type='AUTHORIZED_DETECTED',
            description=description,
            user_name=user_name
        )
    
    def log_unauthorized_detected(self, capture_id: int):
        """Log when an unauthorized face is detected and captured."""
        db.add_log(
            event_type='UNAUTHORIZED_DETECTED',
            description=f"Unauthorized face captured (Capture ID: {capture_id})"
        )
    
    def log_registration_success(self, user_name: str, user_id: int):
        """Log successful user registration."""
        db.add_log(
            event_type='REGISTRATION_SUCCESS',
            description=f"New user '{user_name}' registered (ID: {user_id})",
            user_name=user_name
        )
    
    def log_registration_rejected(self, attempted_name: str, matched_name: str):
        """Log rejected registration due to duplicate."""
        db.add_log(
            event_type='REGISTRATION_REJECTED',
            description=f"Registration rejected: '{attempted_name}' matches existing user '{matched_name}'",
            user_name=attempted_name
        )
    
    def log_user_deleted(self, user_name: str, user_id: int):
        """Log when an authorized user is deleted."""
        db.add_log(
            event_type='USER_DELETED',
            description=f"Authorized user '{user_name}' (ID: {user_id}) deleted",
            user_name=user_name
        )
    
    def log_unauthorized_deleted(self, capture_id: int):
        """Log when an unauthorized capture is deleted."""
        db.add_log(
            event_type='UNAUTHORIZED_DELETED',
            description=f"Unauthorized capture (ID: {capture_id}) deleted"
        )
    
    def log_unauthorized_all_deleted(self, count: int):
        """Log when all unauthorized captures are deleted."""
        db.add_log(
            event_type='UNAUTHORIZED_ALL_DELETED',
            description=f"All unauthorized captures deleted ({count} total)"
        )
    
    def log_system_start(self):
        """Log system startup."""
        db.add_log(
            event_type='SYSTEM_START',
            description='Face authorization system started'
        )
    
    def log_system_stop(self):
        """Log system shutdown."""
        db.add_log(
            event_type='SYSTEM_STOP',
            description='Face authorization system stopped'
        )
    
    def log_custom(self, event_type: str, description: str, user_name: str = None):
        """Log a custom event."""
        db.add_log(
            event_type=event_type,
            description=description,
            user_name=user_name
        )
    
    # ==================== LOG RETRIEVAL ====================
    
    def get_logs(
        self, 
        event_type: str = None, 
        search: str = None,
        limit: int = 100,
        offset: int = 0
    ) -> List[Dict]:
        """
        Get logs with optional filtering.
        
        Args:
            event_type: Filter by event type
            search: Search term
            limit: Max results
            offset: Pagination offset
            
        Returns:
            List of log entries
        """
        return db.get_logs(event_type, search, limit, offset)
    
    def get_event_types(self) -> List[str]:
        """Get all available event types."""
        return db.get_event_types()
    
    def get_log_count(self, event_type: str = None) -> int:
        """Get total log count."""
        return db.get_log_count(event_type)
    
    # ==================== EXPORT ====================
    
    def export_to_json(self, logs: List[Dict] = None) -> str:
        """
        Export logs to JSON format.
        
        Args:
            logs: Optional specific logs to export (defaults to all)
            
        Returns:
            JSON string
        """
        if logs is None:
            logs = self.get_logs(limit=10000)
        
        # Convert datetime objects to strings
        export_logs = []
        for log in logs:
            log_copy = dict(log)
            if 'timestamp' in log_copy and log_copy['timestamp']:
                if isinstance(log_copy['timestamp'], datetime):
                    log_copy['timestamp'] = log_copy['timestamp'].isoformat()
            export_logs.append(log_copy)
        
        return json.dumps(export_logs, indent=2)
    
    def export_to_csv(self, logs: List[Dict] = None) -> str:
        """
        Export logs to CSV format.
        
        Args:
            logs: Optional specific logs to export (defaults to all)
            
        Returns:
            CSV string
        """
        if logs is None:
            logs = self.get_logs(limit=10000)
        
        if not logs:
            return "id,event_type,description,user_name,timestamp\n"
        
        output = StringIO()
        fieldnames = ['id', 'event_type', 'description', 'user_name', 'timestamp']
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        
        for log in logs:
            row = {k: log.get(k, '') for k in fieldnames}
            writer.writerow(row)
        
        return output.getvalue()
    
    def delete_log(self, log_id: int) -> bool:
        """Delete a single log entry."""
        return db.delete_log(log_id)
        
    def delete_all_logs(self, event_type: str = None) -> int:
        """Delete all logs (optionally filtered by type)."""
        return db.delete_all_logs(event_type)
