"""
Authorized Users Manager Module
Manages authorized users list with CRUD operations
"""
import os
from typing import List, Dict, Optional

from storage.database import db
from logging_system.audit import AuditLogger
import config


class AuthorizedUsersManager:
    """
    Manages the list of authorized users.
    Provides CRUD operations and database refresh.
    """
    
    def __init__(self):
        """Initialize manager."""
        self.logger = AuditLogger()
    
    def get_all_users(self) -> List[Dict]:
        """
        Get all authorized users.
        
        Returns:
            List of user dictionaries
        """
        return db.get_all_authorized_users()
    
    def get_user(self, user_id: int) -> Optional[Dict]:
        """
        Get a specific authorized user.
        
        Args:
            user_id: User ID
            
        Returns:
            User dictionary or None
        """
        return db.get_authorized_user(user_id)
    
    def delete_user(self, user_id: int) -> bool:
        """
        Delete an authorized user.
        
        Args:
            user_id: ID of user to delete
            
        Returns:
            True if deleted successfully
        """
        user = db.get_authorized_user(user_id)
        
        if not user:
            return False
        
        # Delete the associated image
        if user.get('image_path'):
            image_path = os.path.join(config.AUTHORIZED_IMAGES_DIR, user['image_path'])
            if os.path.exists(image_path):
                try:
                    os.remove(image_path)
                except Exception as e:
                    print(f"Error deleting user image: {e}")
        
        # Delete from database
        success = db.delete_authorized_user(user_id)
        
        if success:
            self.logger.log_user_deleted(user['name'], user_id)
        
        return success
    
    def get_user_count(self) -> int:
        """Get total number of authorized users."""
        return db.get_authorized_user_count()
    
    def get_user_image_url(self, user: Dict) -> str:
        """
        Get the URL for a user's face image.
        
        Args:
            user: User dictionary
            
        Returns:
            Image URL path
        """
        if user.get('image_path'):
            return f"/data/authorized/{user['image_path']}"
        return "/static/images/no-face.png"
