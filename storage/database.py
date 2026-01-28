"""
Database Module
SQLite database operations for authorized users, unauthorized captures, and audit logs
"""
import sqlite3
import os
from datetime import datetime
from typing import List, Dict, Optional, Tuple
from contextlib import contextmanager
import config


class Database:
    """
    SQLite database manager for the face authorization system.
    Handles all CRUD operations for users, captures, and logs.
    """
    
    def __init__(self, db_path: str = None):
        """
        Initialize database connection.
        
        Args:
            db_path: Path to SQLite database file
        """
        self.db_path = db_path or config.DATABASE_PATH
        self._init_database()
    
    @contextmanager
    def get_connection(self):
        """Context manager for database connections."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception as e:
            conn.rollback()
            raise e
        finally:
            conn.close()
    
    def _init_database(self):
        """Create database tables if they don't exist."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            # Authorized users table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS authorized_users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    embedding BLOB NOT NULL,
                    image_path TEXT NOT NULL,
                    registered_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            ''')
            
            # Unauthorized captures table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS unauthorized_captures (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    image_path TEXT NOT NULL,
                    source_id TEXT,
                    captured_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            ''')
            
            # Audit logs table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS audit_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_type TEXT NOT NULL,
                    description TEXT,
                    user_name TEXT,
                    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            ''')
            
            # Create indexes for faster queries
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_logs_event ON audit_logs(event_type)')
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_logs_time ON audit_logs(timestamp)')
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_users_name ON authorized_users(name)')
    
    # ==================== AUTHORIZED USERS ====================
    
    def add_authorized_user(self, name: str, embedding: bytes, image_path: str) -> int:
        """
        Add a new authorized user.
        
        Args:
            name: User's name
            embedding: Face embedding as bytes
            image_path: Path to face image
            
        Returns:
            New user's ID
        """
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                'INSERT INTO authorized_users (name, embedding, image_path) VALUES (?, ?, ?)',
                (name, embedding, image_path)
            )
            return cursor.lastrowid
    
    def get_authorized_user(self, user_id: int) -> Optional[Dict]:
        """Get a single authorized user by ID."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute('SELECT * FROM authorized_users WHERE id = ?', (user_id,))
            row = cursor.fetchone()
            return dict(row) if row else None
    
    def get_all_authorized_users(self) -> List[Dict]:
        """Get all authorized users."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute('SELECT * FROM authorized_users ORDER BY registered_at DESC')
            return [dict(row) for row in cursor.fetchall()]
    
    def get_all_embeddings(self) -> List[Tuple[int, str, bytes]]:
        """Get all embeddings with user info for matching."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute('SELECT id, name, embedding FROM authorized_users')
            return [(row['id'], row['name'], row['embedding']) for row in cursor.fetchall()]
    
    def delete_authorized_user(self, user_id: int) -> bool:
        """
        Delete an authorized user.
        
        Args:
            user_id: ID of user to delete
            
        Returns:
            True if deleted, False if not found
        """
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute('DELETE FROM authorized_users WHERE id = ?', (user_id,))
            return cursor.rowcount > 0
    
    def get_authorized_user_count(self) -> int:
        """Get total number of authorized users."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute('SELECT COUNT(*) as count FROM authorized_users')
            return cursor.fetchone()['count']
    
    # ==================== UNAUTHORIZED CAPTURES ====================
    
    def add_unauthorized_capture(self, image_path: str, source_id: str = None) -> int:
        """
        Add a new unauthorized capture.
        
        Args:
            image_path: Path to captured image
            source_id: Optional source identifier (camera ID, etc.)
            
        Returns:
            New capture's ID
        """
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                'INSERT INTO unauthorized_captures (image_path, source_id) VALUES (?, ?)',
                (image_path, source_id)
            )
            return cursor.lastrowid
    
    def get_unauthorized_capture(self, capture_id: int) -> Optional[Dict]:
        """Get a single unauthorized capture by ID."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute('SELECT * FROM unauthorized_captures WHERE id = ?', (capture_id,))
            row = cursor.fetchone()
            return dict(row) if row else None
    
    def get_all_unauthorized_captures(self, limit: int = 100) -> List[Dict]:
        """Get all unauthorized captures (with optional limit)."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                'SELECT * FROM unauthorized_captures ORDER BY captured_at DESC LIMIT ?',
                (limit,)
            )
            return [dict(row) for row in cursor.fetchall()]
    
    def delete_unauthorized_capture(self, capture_id: int) -> bool:
        """Delete a single unauthorized capture."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute('DELETE FROM unauthorized_captures WHERE id = ?', (capture_id,))
            return cursor.rowcount > 0
    
    def delete_all_unauthorized_captures(self) -> int:
        """Delete all unauthorized captures. Returns count deleted."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute('SELECT COUNT(*) as count FROM unauthorized_captures')
            count = cursor.fetchone()['count']
            cursor.execute('DELETE FROM unauthorized_captures')
            return count
    
    def get_unauthorized_capture_count(self) -> int:
        """Get total number of unauthorized captures."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute('SELECT COUNT(*) as count FROM unauthorized_captures')
            return cursor.fetchone()['count']
    
    # ==================== AUDIT LOGS ====================
    
    def add_log(self, event_type: str, description: str = None, user_name: str = None) -> int:
        """
        Add an audit log entry.
        
        Args:
            event_type: Type of event (see config.LOG_EVENTS)
            description: Optional event description
            user_name: Optional associated user name
            
        Returns:
            New log entry ID
        """
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                'INSERT INTO audit_logs (event_type, description, user_name) VALUES (?, ?, ?)',
                (event_type, description, user_name)
            )
            return cursor.lastrowid
    
    def get_logs(
        self, 
        event_type: str = None, 
        search: str = None,
        limit: int = 100,
        offset: int = 0
    ) -> List[Dict]:
        """
        Get audit logs with optional filtering.
        
        Args:
            event_type: Filter by event type
            search: Search in description and user_name
            limit: Maximum number of results
            offset: Offset for pagination
            
        Returns:
            List of log entries
        """
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            query = 'SELECT * FROM audit_logs WHERE 1=1'
            params = []
            
            if event_type:
                query += ' AND event_type = ?'
                params.append(event_type)
            
            if search:
                query += ' AND (description LIKE ? OR user_name LIKE ?)'
                params.extend([f'%{search}%', f'%{search}%'])
            
            query += ' ORDER BY timestamp DESC LIMIT ? OFFSET ?'
            params.extend([limit, offset])
            
            cursor.execute(query, params)
            return [dict(row) for row in cursor.fetchall()]
    
    def get_log_count(self, event_type: str = None) -> int:
        """Get total number of logs (optionally filtered by type)."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            if event_type:
                cursor.execute(
                    'SELECT COUNT(*) as count FROM audit_logs WHERE event_type = ?',
                    (event_type,)
                )
            else:
                cursor.execute('SELECT COUNT(*) as count FROM audit_logs')
            return cursor.fetchone()['count']
    
    def get_event_types(self) -> List[str]:
        """Get all distinct event types in logs."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute('SELECT DISTINCT event_type FROM audit_logs')
            return [row['event_type'] for row in cursor.fetchall()]

    def delete_log(self, log_id: int) -> bool:
        """Delete a single log entry."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute('DELETE FROM audit_logs WHERE id = ?', (log_id,))
            return cursor.rowcount > 0

    def delete_all_logs(self, event_type: str = None) -> int:
        """
        Delete all logs (optionally filtered by type).
        
        Args:
            event_type: If provided, delete only logs of this type
            
        Returns:
            Number of deleted logs
        """
        with self.get_connection() as conn:
            cursor = conn.cursor()
            if event_type:
                cursor.execute('DELETE FROM audit_logs WHERE event_type = ?', (event_type,))
            else:
                cursor.execute('DELETE FROM audit_logs')
            return cursor.rowcount


# Global database instance
db = Database()
