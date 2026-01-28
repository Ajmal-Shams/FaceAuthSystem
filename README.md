# Multi-Face Detection & Authorization System

A real-time, multi-face detection and recognition system that simultaneously identifies authorized and unauthorized individuals with strict separation, secure registration with duplicate prevention, and comprehensive audit logging.

## Features

- 🎯 **Multi-Face Detection**: Detect and track multiple faces simultaneously
- 🔐 **Authorization System**: Classify faces as authorized or unauthorized in real-time
- 📝 **Secure Registration**: One-time registration with duplicate prevention
- 👥 **User Management**: Full CRUD operations for authorized users
- 📸 **Unauthorized Capture**: Automatic capture and storage of unknown faces
- 📊 **Audit Logging**: Comprehensive, searchable, exportable event logs
- 🌐 **Web Interface**: Real-time dashboard with live video streaming

## Requirements

- Python 3.8+
- Webcam (for live detection)
- CMake and C++ compiler (for dlib)

## Installation

```bash
# Clone or navigate to project directory
cd FaceAuthSystem

# Create virtual environment
python -m venv venv

# Activate virtual environment
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## Quick Start

```bash
# Run the application
python app.py

# Open browser to:
# http://localhost:5000
```

## Project Structure

```
FaceAuthSystem/
├── app.py                 # Flask application entry point
├── config.py              # Configuration settings
├── requirements.txt       # Python dependencies
├── core/                  # Face detection & recognition
├── auth/                  # Authorization & registration
├── storage/               # Database & file operations
├── logging_system/        # Audit logging
├── static/                # CSS & JavaScript
├── templates/             # HTML templates
└── data/                  # Database & captured images
```

## Usage

### 1. Live Detection
Navigate to the home page to start real-time face detection. Authorized faces are marked with green boxes, unauthorized with red.

### 2. Register New User
Go to `/register` to add a new authorized user. The system prevents duplicate registrations automatically.

### 3. Manage Authorized Users
View and delete authorized users at `/authorized`.

### 4. View Unauthorized Captures
Browse captured unauthorized faces at `/unauthorized`.

### 5. Audit Logs
Search and filter all system events at `/logs`.

## Configuration

Edit `config.py` to customize:
- Detection model (HOG/CNN)
- Recognition threshold
- Camera source
- Database path

## License

MIT License
