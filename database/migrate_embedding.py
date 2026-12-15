
import json
import numpy as np

from pgvector import Vector
from pgvector.psycopg import register_vector
from psycopg.types.json import Jsonb

from database.connections import get_connection

from src.config import PROCESSED_DIR
EMBEDDINGS_FILE = PROCESSED_DIR / "embeddings_full.npy"
PATHS_FILE = PROCESSED_DIR / "image_paths_full.json"
METADATA_FILE = PROCESSED_DIR / "metadata_full.json"
BATCH_SIZE = 500


def load_index():
    """Load and validate the existing full CLIP index."""

    embeddings = np.load(EMBEDDINGS_FILE, mmap_mode="r")

    with open(PATHS_FILE, "r", encoding="utf-8") as file:
        paths = json.load(file)

    with open(METADATA_FILE, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    if not (len(embeddings) == len(paths) == len(metadata)):
        raise ValueError("Embedding, path, and metadata counts do not match.")

    if embeddings.ndim != 2 or embeddings.shape[1] != 512:
        raise ValueError(f"Unexpected embedding shape: {embeddings.shape}")

    for i, item in enumerate(metadata):
        if item.get("image_path") != paths[i]:
            raise ValueError(f"Path/metadata mismatch at index {i}")

    print(f"Index loaded: {len(embeddings)} images")
    print(f"Embedding dimensions: {embeddings.shape[1]}")

    return embeddings, paths, metadata


def migrate_embeddings():
    embeddings, paths, metadata = load_index()

    total = len(embeddings)
    processed = 0

    insert_query = """
        INSERT INTO image_embeddings
            (image_path, embedding, category, metadata)
        VALUES (%s, %s, %s, %s)
        ON CONFLICT (image_path) DO NOTHING;
    """

    with get_connection() as conn:
        register_vector(conn)

        with conn.cursor() as cursor:

            for start in range(0, total, BATCH_SIZE):
                end = min(start + BATCH_SIZE, total)

                records = []

                for i in range(start, end):
                    item = metadata[i]

                    records.append((
                        paths[i],
                        Vector(embeddings[i].tolist()),
                        item["category"],
                        Jsonb(item)
                    ))

                try:
                    cursor.executemany(insert_query, records)
                    conn.commit()

                except Exception:
                    conn.rollback()
                    raise

                processed = end

                percentage = (processed / total) * 100

                print(
                    f"Progress: {processed}/{total} "
                    f"({percentage:.2f}%)"
                )

    print("\nMigration process completed.")


if __name__ == "__main__":
    migrate_embeddings()
