import face_recognition
import numpy as np

def get_embedding(face_rgb_image):
    # face_rgb_image must be RGB image with 8bit values
    encodings = face_recognition.face_encodings(face_rgb_image)
    if len(encodings) == 0:
        return None
    return encodings[0]
