import cv2
from ultralytics import YOLO
import numpy as np
import sys
import os

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
sys.path.append(ROOT_DIR)

from scripts.face_embedding import get_embedding
from scripts.utils import crop_face, load_embeddings_db_sqlite

def recognize_person():
    model = YOLO(os.path.join(ROOT_DIR, 'models', 'yolov8n-face.pt'))

    embeddings_db = load_embeddings_db_sqlite()
    names = list(embeddings_db.keys())
    embeddings = np.array(list(embeddings_db.values()))

    cap = cv2.VideoCapture(0)
    print("📷 Starting webcam... Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame)
        boxes = results[0].boxes.xyxy.cpu().numpy()

        for box in boxes:
            face = crop_face(frame, box)
            if face.size == 0:
                continue

            face_rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
            embedding = get_embedding(face_rgb)
            if embedding is None:
                continue

            # Compute distances to all registered embeddings
            distances = np.linalg.norm(embeddings - embedding, axis=1)
            min_dist_idx = np.argmin(distances)
            min_dist = distances[min_dist_idx]

            # Threshold for recognition
            threshold = 0.6  # Adjust as needed

            if min_dist < threshold:
                name = names[min_dist_idx]
            else:
                name = "Unknown"

            # Draw bounding box and name
            x1, y1, x2, y2 = box.astype(int)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"{name}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (0, 255, 0), 2)

        cv2.imshow("Recognition", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    recognize_person()
