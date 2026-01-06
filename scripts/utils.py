import json
import os
import sqlite3
import numpy as np

EMBEDDINGS_JSON = os.path.join(os.path.dirname(__file__), '..', 'embedding.json')
DATABASE_FILE = os.path.join(os.path.dirname(__file__), '..', 'embeddings.db')

def load_embeddings_db():
    if not os.path.exists(EMBEDDINGS_JSON):
        return {}
    with open(EMBEDDINGS_JSON, 'r') as f:
        data = json.load(f)
    return {name: np.array(embedding) for name, embedding in data.items()}

def save_embeddings_db(embeddings_dict):
    data = {name: embedding.tolist() for name, embedding in embeddings_dict.items()}
    with open(EMBEDDINGS_JSON, 'w') as f:
        json.dump(data, f, indent=4)

def init_db():
    conn = sqlite3.connect(DATABASE_FILE)
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS embeddings (
            name TEXT PRIMARY KEY,
            embedding BLOB
        )
    ''')
    conn.commit()
    conn.close()

def save_embedding_db(name, embedding):
    conn = sqlite3.connect(DATABASE_FILE)
    c = conn.cursor()
    embedding_blob = embedding.tobytes()
    c.execute('''
        INSERT INTO embeddings (name, embedding)
        VALUES (?, ?)
        ON CONFLICT(name) DO UPDATE SET embedding=excluded.embedding
    ''', (name, embedding_blob))
    conn.commit()
    conn.close()

def load_embeddings_db_sqlite():
    conn = sqlite3.connect(DATABASE_FILE)
    c = conn.cursor()
    c.execute('SELECT name, embedding FROM embeddings')
    rows = c.fetchall()
    conn.close()

    embeddings = {}
    for name, blob in rows:
        embedding = np.frombuffer(blob, dtype=np.float64)
        embeddings[name] = embedding
    return embeddings

def crop_face(frame, box):
    x1, y1, x2, y2 = box.astype(int)
    return frame[y1:y2, x1:x2]
