
import json
import numpy as np

from pgvector import Vector
from psycopg.types.json import Jsonb

from database.connections import get_connection
from pgvector.psycopg import register_vector
from src.config import PROCESSED_DIR

EMBEDDINGS_FILE = PROCESSED_DIR / "embeddings_full.npy"
PATHS_FILE = PROCESSED_DIR / "image_paths_full.json"
METADATA_FILE = PROCESSED_DIR / "metadata_full.json"


def insert_sample(batch_size=10):
    embeddings = np.load(EMBEDDINGS_FILE, mmap_mode="r")

    with open(PATHS_FILE, "r", encoding="utf-8") as file:
        paths = json.load(file)

    with open(METADATA_FILE, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    if not (len(embeddings) == len(paths) == len(metadata)):
        raise ValueError("Embedding, path, and metadata counts do not match.")

    records = []

    for i in range(min(batch_size, len(embeddings))):
        item = metadata[i]

        records.append((
            paths[i],
            Vector(embeddings[i].tolist()),
            item["category"],
            Jsonb(item)
        ))

    with get_connection() as conn:
        register_vector(conn)
        with conn.cursor() as cursor:
            cursor.executemany(
                """
                INSERT INTO image_embeddings
                    (image_path, embedding, category, metadata)
                VALUES (%s, %s, %s, %s)
                ON CONFLICT (image_path) DO NOTHING;
                """,
                records
            )

    print(f"Processed {len(records)} sample records.")


if __name__ == "__main__":
    insert_sample()
