
import json
import time
import numpy as np

from pathlib import Path
from statistics import mean, median

from pgvector import Vector
from pgvector.psycopg import register_vector

from database.connections import get_connection


ROOT = Path(__file__).resolve().parents[1]

EMBEDDINGS_FILE = ROOT / "data/processed/embeddings_full.npy"
PATHS_FILE = ROOT / "data/processed/image_paths_full.json"

TOP_K = 10
QUERY_COUNT = 20
WARMUP_RUNS = 2
REPEATS = 3
RANDOM_SEED = 42


def load_index():
    embeddings = np.load(EMBEDDINGS_FILE, mmap_mode="r")

    with open(PATHS_FILE, "r", encoding="utf-8") as file:
        paths = json.load(file)

    if len(embeddings) != len(paths):
        raise ValueError("Embedding and path counts do not match.")

    return embeddings, paths


def numpy_search(query_vector, matrix, exclude_index):
    scores = matrix @ query_vector
    scores[exclude_index] = -np.inf

    candidates = np.argpartition(
        -scores, TOP_K
    )[:TOP_K]

    candidates = candidates[
        np.argsort(-scores[candidates])
    ]

    return candidates


def benchmark_numpy(embeddings, query_indices):
    timings = []

    for index in query_indices:
        query_vector = embeddings[index]

        for _ in range(REPEATS):
            start = time.perf_counter()

            numpy_search(
                query_vector,
                embeddings,
                index
            )

            elapsed = time.perf_counter() - start
            timings.append(elapsed * 1000)

    return timings


def benchmark_postgres(embeddings, paths, query_indices):
    timings = []

    sql = """
        SELECT image_path
        FROM image_embeddings
        WHERE image_path != %s
        ORDER BY embedding <=> %s
        LIMIT %s;
    """

    with get_connection() as conn:
        register_vector(conn)

        with conn.cursor() as cursor:

            # Warm-up queries
            for index in query_indices[:WARMUP_RUNS]:
                vector = Vector(embeddings[index].tolist())

                cursor.execute(
                    sql,
                    (paths[index], vector, TOP_K)
                )
                cursor.fetchall()

            # Measured queries
            for index in query_indices:
                vector = Vector(embeddings[index].tolist())

                for _ in range(REPEATS):
                    start = time.perf_counter()

                    cursor.execute(
                        sql,
                        (paths[index], vector, TOP_K)
                    )

                    results = cursor.fetchall()

                    elapsed = time.perf_counter() - start

                    if len(results) != TOP_K:
                        raise RuntimeError(
                            f"Expected {TOP_K} results, got {len(results)}"
                        )

                    timings.append(elapsed * 1000)

    return timings


def print_statistics(name, timings):
    print(f"\n{name}")

    print(f"Runs: {len(timings)}")
    print(f"Average: {mean(timings):.3f} ms")
    print(f"Median: {median(timings):.3f} ms")
    print(f"P95: {np.percentile(timings, 95):.3f} ms")
    print(f"Minimum: {min(timings):.3f} ms")
    print(f"Maximum: {max(timings):.3f} ms")


def main():
    print("Loading full CLIP index...")

    embeddings, paths = load_index()

    print(f"Images: {len(paths)}")
    print(f"Dimensions: {embeddings.shape[1]}")

    rng = np.random.default_rng(RANDOM_SEED)

    query_indices = rng.choice(
        len(paths),
        size=QUERY_COUNT,
        replace=False
    )

    print(f"Benchmark queries: {QUERY_COUNT}")
    print(f"Measured repetitions: {REPEATS}")

    print("\nBenchmarking NumPy...")
    numpy_timings = benchmark_numpy(
        embeddings,
        query_indices
    )

    print("Benchmarking PostgreSQL...")
    postgres_timings = benchmark_postgres(
        embeddings,
        paths,
        query_indices
    )

    print("\n========== BENCHMARK RESULTS ==========")

    print_statistics("NUMPY", numpy_timings)
    print_statistics("POSTGRESQL", postgres_timings)

    numpy_avg = mean(numpy_timings)
    postgres_avg = mean(postgres_timings)

    print("\n========== PERFORMANCE COMPARISON ==========")

    print(f"NumPy average: {numpy_avg:.3f} ms")
    print(f"PostgreSQL average: {postgres_avg:.3f} ms")

    if numpy_avg < postgres_avg:
        print(
            f"NumPy is {postgres_avg / numpy_avg:.2f}x faster."
        )
    else:
        print(
            f"PostgreSQL is {numpy_avg / postgres_avg:.2f}x faster."
        )


if __name__ == "__main__":
    main()
