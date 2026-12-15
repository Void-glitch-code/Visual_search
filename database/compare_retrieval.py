
import json
import numpy as np

from pgvector import Vector
from pgvector.psycopg import register_vector

from database.connections import get_connection
from models.similarity import search
from src.config import PROCESSED_DIR

EMBEDDINGS_FILE = PROCESSED_DIR / "embeddings_full.npy"
PATHS_FILE = PROCESSED_DIR / "image_paths_full.json"

QUERY_INDEX = 0
TOP_K = 10


def compare_retrieval():

    # Load the full NumPy index
    embeddings = np.load(EMBEDDINGS_FILE, mmap_mode="r")

    with open(PATHS_FILE, "r", encoding="utf-8") as file:
        paths = json.load(file)

    if len(embeddings) != len(paths):
        raise ValueError("Embedding and path counts do not match.")

    # Select the same query for both retrieval engines
    query_vector = embeddings[QUERY_INDEX]
    query_path = paths[QUERY_INDEX]

    print(f"Query image: {query_path}")

    # NumPy retrieval
    numpy_results = search(
        query_vector,
        embeddings,
        k=TOP_K,
        exclude=QUERY_INDEX
    )

    numpy_results = [
        (paths[index], score)
        for index, score in numpy_results
    ]

    # PostgreSQL retrieval
    with get_connection() as conn:
        register_vector(conn)

        with conn.cursor() as cursor:
            query = """
                SELECT
                    image_path,
                    1 - (embedding <=> %s) AS similarity
                FROM image_embeddings
                WHERE image_path != %s
                ORDER BY embedding <=> %s
                LIMIT %s;
            """

            vector = Vector(query_vector.tolist())

            cursor.execute(
                query,
                (vector, query_path, vector, TOP_K)
            )

            postgres_results = cursor.fetchall()

    # Display results
    print("\nNUMPY TOP-10")

    for rank, (path, score) in enumerate(numpy_results, 1):
        print(f"{rank}. {path} | {score:.8f}")

    print("\nPOSTGRESQL TOP-10")

    for rank, (path, score) in enumerate(postgres_results, 1):
        print(f"{rank}. {path} | {score:.8f}")

    # Compare rankings
    numpy_paths = [path for path, _ in numpy_results]
    postgres_paths = [path for path, _ in postgres_results]

    matching_positions = sum(
        a == b
        for a, b in zip(numpy_paths, postgres_paths)
    )

    numpy_scores = np.array(
        [score for _, score in numpy_results]
    )

    postgres_scores = np.array(
        [score for _, score in postgres_results]
    )

    score_differences = np.abs(
        numpy_scores - postgres_scores
    )

    print("\nCOMPARISON SUMMARY")
    print(f"Query excluded: {query_path not in postgres_paths}")
    print(f"Matching rankings: {matching_positions}/{TOP_K}")
    print(f"Identical ranking: {numpy_paths == postgres_paths}")
    print(f"Maximum score difference: {score_differences.max():.10f}")
    print(
        "Scores equivalent:",
        np.allclose(numpy_scores, postgres_scores, atol=1e-5)
    )


if __name__ == "__main__":
    compare_retrieval()
