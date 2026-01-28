
import face_recognition
import numpy as np
import dlib

print(f"Dlib version: {dlib.__version__}")

# Case 1: Contiguous
print("\n--- Testing Contiguous ---")
try:
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    face_loc = (10, 90, 90, 10)
    print(f"Image flags: {img.flags['C_CONTIGUOUS']}")
    encodings = face_recognition.face_encodings(img, known_face_locations=[face_loc], num_jitters=1)
    print("Success!")
except Exception as e:
    print(f"Error: {e}")

# Case 2: Strided (Simulation of frame[:,:,::-1])
print("\n--- Testing Strided ---")
try:
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    img_strided = img[:, :, ::-1]
    face_loc = (10, 90, 90, 10)
    print(f"Image flags: {img_strided.flags['C_CONTIGUOUS']}")
    
    # Try calling dlib directly as face_recognition might copy internally?
    # face_recognition converts to css (RGB) internally.
    # If we pass BGR, face_encodings doesn't know. 
    # But usually we do frame[:,:,::-1] BEFORE passing.
    
    encodings = face_recognition.face_encodings(img_strided, known_face_locations=[face_loc], num_jitters=1)
    print("Success!")
except Exception as e:
    print(f"Error: {e}")
