"""
Multi-Face Detection & Authorization System
Flask Application Entry Point
"""
import os
import cv2
import base64
import numpy as np
from datetime import datetime
from flask import Flask, render_template, Response, request, jsonify, send_from_directory
# SocketIO removed for simpler video streaming
import dlib
import face_recognition
import threading
import time

import config
from core.processor import FaceProcessor
from core.camera import CameraStream

from core.embedder import FaceEmbedder
from auth.registrar import UserRegistrar, UnauthorizedCapture
from auth.manager import AuthorizedUsersManager
from storage.database import db
from logging_system.audit import AuditLogger

# Initialize Flask app
app = Flask(__name__)
app.config['SECRET_KEY'] = config.SECRET_KEY
# Using plain Flask with threaded mode for reliable video streaming

# Initialize components
processor = FaceProcessor()
registrar = UserRegistrar()
unauthorized_capture = UnauthorizedCapture()
user_manager = AuthorizedUsersManager()
logger = AuditLogger()
camera_stream = CameraStream()
camera_stream.start()

# Processing Lock (Critical for dlib thread safety)
processing_lock = threading.Lock()





def load_authorized_users():
    """Load all authorized users into the processor."""
    users = db.get_all_authorized_users()
    user_list = []
    for user in users:
        user_list.append({
            'id': user['id'],
            'name': user['name'],
            'embedding': user['embedding']
        })
    processor.load_authorized_users(user_list)


# Load users on startup
load_authorized_users()
logger.log_system_start()


# ==================== ROUTES ====================

@app.route('/')
def index():
    """Main dashboard with live detection."""
    return render_template('index.html')


@app.route('/register')
def register_page():
    """User registration page."""
    return render_template('register.html')


@app.route('/authorized')
def authorized_page():
    """Authorized users management page."""
    users = user_manager.get_all_users()
    return render_template('authorized.html', users=users)


@app.route('/unauthorized')
def unauthorized_page():
    """Unauthorized captures page."""
    captures = db.get_all_unauthorized_captures()
    return render_template('unauthorized.html', captures=captures)


@app.route('/logs')
def logs_page():
    """Audit logs page."""
    event_types = logger.get_event_types()
    return render_template('logs.html', event_types=event_types)


@app.route('/data/authorized/<filename>')
def serve_authorized_image(filename):
    """Serve authorized user images."""
    return send_from_directory(config.AUTHORIZED_IMAGES_DIR, filename)


@app.route('/data/unauthorized/<filename>')
def serve_unauthorized_image(filename):
    """Serve unauthorized capture images."""
    return send_from_directory(config.UNAUTHORIZED_IMAGES_DIR, filename)


# ==================== API ENDPOINTS ====================

@app.route('/api/register', methods=['POST'])
def api_register():
    """API endpoint for user registration."""
    try:
        data = request.json
        name = data.get('name', '').strip()
        image_data = data.get('image', '')
        
        if not name:
            return jsonify({'success': False, 'message': 'Name is required'})
        
        if not image_data:
            return jsonify({'success': False, 'message': 'Image is required'})
        
        # Decode base64 image
        image_bytes = base64.b64decode(image_data.split(',')[1] if ',' in image_data else image_data)
        nparr = np.frombuffer(image_bytes, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if frame is None:
            return jsonify({'success': False, 'message': 'Invalid image data'})
        
        # Register user
        with processing_lock:
            success, message, user_id = registrar.register_user(frame, name)
        
        if success:
            # Reload authorized users
            load_authorized_users()
        
        return jsonify({'success': success, 'message': message, 'user_id': user_id})
        
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)})


@app.route('/api/users', methods=['GET'])
def api_get_users():
    """Get all authorized users."""
    users = user_manager.get_all_users()
    result = []
    for user in users:
        result.append({
            'id': user['id'],
            'name': user['name'],
            'image_url': f"/data/authorized/{user['image_path']}",
            'registered_at': str(user['registered_at'])
        })
    return jsonify({'users': result})


@app.route('/api/users/<int:user_id>', methods=['DELETE'])
def api_delete_user(user_id):
    """Delete an authorized user."""
    success = user_manager.delete_user(user_id)
    if success:
        load_authorized_users()
        return jsonify({'success': True, 'message': 'User deleted successfully'})
    return jsonify({'success': False, 'message': 'User not found'})


@app.route('/api/unauthorized', methods=['GET'])
def api_get_unauthorized():
    """Get all unauthorized captures."""
    captures = db.get_all_unauthorized_captures()
    result = []
    for capture in captures:
        result.append({
            'id': capture['id'],
            'image_url': f"/data/unauthorized/{capture['image_path']}",
            'captured_at': str(capture['captured_at']),
            'source_id': capture['source_id']
        })
    return jsonify({'captures': result})


@app.route('/api/unauthorized/<int:capture_id>', methods=['DELETE'])
def api_delete_unauthorized(capture_id):
    """Delete an unauthorized capture."""
    success = unauthorized_capture.delete_capture(capture_id)
    return jsonify({'success': success})


@app.route('/api/unauthorized/all', methods=['DELETE'])
def api_delete_all_unauthorized():
    """Delete all unauthorized captures."""
    count = unauthorized_capture.delete_all_captures()
    return jsonify({'success': True, 'count': count})


@app.route('/api/logs', methods=['GET'])
def api_get_logs():
    """Get audit logs with filtering."""
    event_type = request.args.get('event_type', None)
    search = request.args.get('search', None)
    limit = int(request.args.get('limit', 100))
    offset = int(request.args.get('offset', 0))
    
    if event_type == '':
        event_type = None
    
    logs = logger.get_logs(event_type, search, limit, offset)
    total = logger.get_log_count(event_type)
    
    return jsonify({
        'logs': logs,
        'total': total,
        'limit': limit,
        'offset': offset
    })


@app.route('/api/logs/<int:log_id>', methods=['DELETE'])
def api_delete_log(log_id):
    """Delete a single log entry."""
    success = logger.delete_log(log_id)
    return jsonify({'success': success})


@app.route('/api/logs/all', methods=['DELETE'])
def api_delete_all_logs():
    """Delete all logs (optionally filtered by type)."""
    event_type = request.args.get('event_type', None)
    if event_type == '':
        event_type = None
        
    count = logger.delete_all_logs(event_type)
    return jsonify({'success': True, 'count': count})


@app.route('/api/logs/export/<format>')
def api_export_logs(format):
    """Export logs in specified format."""
    event_type = request.args.get('event_type', None)
    
    if event_type == '':
        event_type = None
    
    logs = logger.get_logs(event_type, limit=10000)
    
    if format == 'json':
        return logger.export_to_json(logs), 200, {
            'Content-Type': 'application/json',
            'Content-Disposition': 'attachment; filename=audit_logs.json'
        }
    elif format == 'csv':
        return logger.export_to_csv(logs), 200, {
            'Content-Type': 'text/csv',
            'Content-Disposition': 'attachment; filename=audit_logs.csv'
        }
    
    return jsonify({'error': 'Invalid format'}), 400


@app.route('/api/stats', methods=['GET'])
def api_get_stats():
    """Get system statistics."""
    return jsonify({
        'authorized_count': db.get_authorized_user_count(),
        'unauthorized_count': db.get_unauthorized_capture_count(),
        'log_count': logger.get_log_count()
    })


# ==================== VIDEO STREAMING ====================

def generate_frames():
    """Generate video frames for streaming."""
    # Process every Nth frame for performance
    process_every_n_frames = 3
    frame_count = 0
    last_result = None
    
    # Track captured faces for this session
    captured_faces = set()
    
    while True:
        try:
            # Get frame from persistent stream
            frame = camera_stream.get_frame()
            
            if frame is None:
                # Wait for camera to be ready
                time.sleep(0.1)
                continue
            
            frame_count += 1
            
            # Process only every Nth frame to reduce Lag
            if frame_count % process_every_n_frames == 0 or last_result is None:
                # Process frame
                # Thread-safe processing
                with processing_lock:
                    result = processor.process_frame(frame)
                
                last_result = result
                
                # Capture unauthorized faces
                for face in result['faces']:
                    if not face['classification'].get('is_authorized', False):
                        face_id = face['id']
                        if face_id not in captured_faces:
                            cap_success, _ = unauthorized_capture.capture_unauthorized_face(
                                frame, face['location'], face_id
                            )
                            if cap_success:
                                captured_faces.add(face_id)
            
            # Draw overlay from last result
            if last_result:
                 for face_data in last_result.get('faces', []):
                     top, right, bottom, left = face_data['location']
                     is_auth = face_data['classification'].get('is_authorized', False)
                     name = face_data['classification'].get('name', 'Unknown')
                     color = (0, 255, 0) if is_auth else (0, 0, 255)
                     cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
                     cv2.putText(frame, name, (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            
            # Encode frame
            ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
            frame_bytes = buffer.tobytes()
            
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
                   
            # Small sleep to yield CPU
            time.sleep(0.01)

        except Exception as e:
            print(f"Error in frame processing: {e}")
            time.sleep(0.1)



# Global storage for registration frame
current_registration_frame = None

def generate_registration_frames():
    """Generate frames for registration (with face mesh)."""
    global current_registration_frame
    
    while True:
        try:
            # Get frame from persistent stream
            frame = camera_stream.get_frame()
            
            if frame is None:
                # Wait for camera to be ready
                time.sleep(0.1)
                continue
                
            # Process for registration (mesh)
            with processing_lock:
                result = processor.process_registration_frame(frame)
            
            # Update global for snapshot
            current_registration_frame = result['clean_frame']
                
            # Encode
            ret, buffer = cv2.imencode('.jpg', result['frame'], [cv2.IMWRITE_JPEG_QUALITY, 80])
            frame_bytes = buffer.tobytes()
            
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
                   
            # Small sleep to yield CPU
            time.sleep(0.01)

        except Exception as e:
            print(f"Error in reg stream: {e}")
            time.sleep(0.1)
                       



def generate_error_frame(text):
    """Helper for error frames."""
    error_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.putText(error_frame, text, (50, 240), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    ret, buffer = cv2.imencode('.jpg', error_frame)
    frame_bytes = buffer.tobytes()
    yield (b'--frame\r\n'  b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')


@app.route('/video_feed')
def video_feed():
    """Video streaming route."""
    return Response(
        generate_frames(),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )


@app.route('/register_feed')
def register_feed():
    """Registration video streaming route."""
    return Response(
        generate_registration_frames(),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )


@app.route('/api/register/snapshot', methods=['POST'])
def api_register_snapshot():
    """Capture current frame for registration."""
    global current_registration_frame
    if current_registration_frame is None:
        return jsonify({'success': False, 'message': 'No frame available'})
    
    # Encode to base64
    ret, buffer = cv2.imencode('.jpg', current_registration_frame)
    img_str = base64.b64encode(buffer).decode('utf-8')
    img_data = f"data:image/jpeg;base64,{img_str}"
    
    return jsonify({'success': True, 'image': img_data})


@app.route('/api/stream/start', methods=['POST'])
def start_stream():
    """Start video streaming."""
    global is_streaming
    is_streaming = True
    return jsonify({'success': True})


@app.route('/api/stream/stop', methods=['POST'])
def stop_stream():
    """Stop video streaming."""
    global is_streaming
    is_streaming = False
    processor.reset_tracker()
    return jsonify({'success': True})


# ==================== MAIN ====================

@app.teardown_appcontext
def shutdown_session(exception=None):
    """Cleanup on shutdown."""
    pass


if __name__ == '__main__':
    print("=" * 60)
    print("Multi-Face Detection & Authorization System")
    print("=" * 60)
    print(f"Versions: dlib={dlib.__version__}, face_recognition={face_recognition.__version__}")
    print("=" * 60)
    print(f"Open browser to: http://localhost:{config.PORT}")
    print("=" * 60)
    
    try:
        app.run(host=config.HOST, port=config.PORT, debug=False, threaded=True)
    finally:
        logger.log_system_stop()
        release_camera()
