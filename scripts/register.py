import cv2
from ultralytics import YOLO
import numpy as np
import sys
import os

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
sys.path.append(ROOT_DIR)

from scripts.face_embedding import get_embedding
from scripts.utils import crop_face, load_embeddings_db, save_embeddings_db, save_embedding_db, init_db

def register_person():
    init_db()
    embeddings_db = load_embeddings_db()

    model = YOLO(os.path.join(ROOT_DIR, 'models', 'yolov8n-face.pt'))

    name = input("🧑 Enter name to register: ").strip()
    if not name:
        print("⚠️ Name cannot be empty.")
        return

    cap = cv2.VideoCapture(0)
    print("📷 Starting webcam... Please look at the camera.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("❌ Failed to read frame from webcam")
            break

        results = model(frame)
        boxes = results[0].boxes.xyxy.cpu().numpy()

        if len(boxes) == 0:
            cv2.imshow("Register - No Face Detected", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            continue

        # Crop the first detected face
        face = crop_face(frame, boxes[0])
        if face.size == 0:
            continue

        face_rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)

        cv2.imshow("Register - Face Detected", frame)
        key = cv2.waitKey(1)

        # When user presses 'r' register embedding
        if key == ord('r'):
            embedding = get_embedding(face_rgb)
            if embedding is None:
                print("⚠️ Could not generate embedding. Try again.")
                continue

            embeddings_db[name] = embedding
            save_embeddings_db(embeddings_db)      # save JSON
            save_embedding_db(name, embedding)     # save SQLite DB
            print(f"✅ Registered '{name}' successfully.")
            break

        elif key == ord('q'):
            print("❌ Registration cancelled.")
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    register_person()
