
import numpy as np

from pgvector import Vector
from pgvector.psycopg import register_vector

from database.connections import get_connection


TOP_K_DEFAULT = 10
EF_SEARCH = 80
EMBEDDING_DIM = 512
MAX_TOP_K = 50


def search_similar_images(query_embedding, top_k=TOP_K_DEFAULT):
    """
    Retrieve the most similar images using PostgreSQL HNSW search.
    """

    # Validate top_k.
    if isinstance(top_k, bool) or not isinstance(top_k, int):
        raise ValueError("top_k must be an integer.")

    if not 1 <= top_k <= MAX_TOP_K:
        raise ValueError("top_k must be between 1 and 50.")

    # Validate embedding.
    embedding = np.asarray(query_embedding, dtype=np.float32)

    if embedding.shape != (EMBEDDING_DIM,):
        raise ValueError(
            f"Expected a {EMBEDDING_DIM}-dimensional embedding."
        )

    if not np.isfinite(embedding).all():
        raise ValueError("Query embedding contains non-finite values.")

    if np.linalg.norm(embedding) == 0:
        raise ValueError("Query embedding cannot be a zero vector.")

    vector = Vector(embedding.tolist())

    query = """
        SELECT
            image_path,
            category,
            metadata,
            1 - (embedding <=> %s) AS similarity
        FROM image_embeddings
        ORDER BY embedding <=> %s
        LIMIT %s;
    """

    with get_connection() as conn:
        register_vector(conn)

        with conn.cursor() as cursor:
            cursor.execute(
                f"SET LOCAL hnsw.ef_search = {EF_SEARCH};"
            )

            cursor.execute(
                query,
                (vector, vector, top_k)
            )

            rows = cursor.fetchall()

    results = []

    for image_path, category, metadata, similarity in rows:
        results.append({
            "image_path": image_path,
            "category": category,
            "metadata": metadata,
            "similarity": float(similarity)
        })

    return results
