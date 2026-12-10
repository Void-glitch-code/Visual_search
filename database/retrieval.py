
from pgvector import Vector
from pgvector.psycopg import register_vector

from database.connections import get_connection


TOP_K_DEFAULT = 10
EF_SEARCH = 40


def search_similar_images(query_embedding, top_k=TOP_K_DEFAULT):

    if len(query_embedding) != 512:
        raise ValueError("Expected a 512-dimensional embedding.")

    if not 1 <= top_k <= 50:
        raise ValueError("top_k must be between 1 and 50.")

    vector = Vector(query_embedding.tolist())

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
