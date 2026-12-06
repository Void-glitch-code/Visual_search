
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
REPEATS = 3
WARMUP_RUNS = 2
RANDOM_SEED = 42
EF_SEARCH = 40


SQL = """
    SELECT image_path
    FROM image_embeddings
    WHERE image_path != %s
    ORDER BY embedding <=> %s
    LIMIT %s;
"""


def load_index():
    embeddings = np.load(EMBEDDINGS_FILE, mmap_mode="r")

    with open(PATHS_FILE, "r", encoding="utf-8") as file:
        paths = json.load(file)

    if len(embeddings) != len(paths):
        raise ValueError("Embedding and path counts do not match.")

    return embeddings, paths


def run_query(cursor, path, vector):
    cursor.execute(SQL, (path, vector, TOP_K))
    return [row[0] for row in cursor.fetchall()]


def benchmark_method(
    cursor,
    embeddings,
    paths,
    query_indices,
    method
):
    timings = []
    results_by_query = {}

    if method == "exact":
        cursor.execute("SET enable_indexscan = off;")
        cursor.execute("SET enable_seqscan = on;")
    else:
        cursor.execute("SET enable_indexscan = on;")
        cursor.execute("SET enable_seqscan = off;")
        cursor.execute(f"SET hnsw.ef_search = {EF_SEARCH};")

    # Warm-up
    for index in query_indices[:WARMUP_RUNS]:
        vector = Vector(embeddings[index].tolist())
        run_query(cursor, paths[index], vector)

    # Measured queries
    for index in query_indices:
        vector = Vector(embeddings[index].tolist())

        for repetition in range(REPEATS):
            start = time.perf_counter()

            results = run_query(
                cursor,
                paths[index],
                vector
            )

            elapsed = time.perf_counter() - start
            timings.append(elapsed * 1000)

            if repetition == 0:
                results_by_query[index] = results

            if len(results) != TOP_K:
                raise RuntimeError(
                    f"{method}: expected {TOP_K} results, "
                    f"got {len(results)}"
                )

    return timings, results_by_query


def calculate_recall(exact_results, hnsw_results):
    recalls = []

    for index, exact_paths in exact_results.items():
        approximate_paths = hnsw_results[index]

        overlap = len(
            set(exact_paths) & set(approximate_paths)
        )

        recalls.append(overlap / TOP_K)

    return recalls


def print_statistics(name, timings):
    print(f"\n{name}")
    print(f"Runs: {len(timings)}")
    print(f"Average: {mean(timings):.3f} ms")
    print(f"Median: {median(timings):.3f} ms")
    print(f"P95: {np.percentile(timings, 95):.3f} ms")
    print(f"Minimum: {min(timings):.3f} ms")
    print(f"Maximum: {max(timings):.3f} ms")


def main():
    embeddings, paths = load_index()

    rng = np.random.default_rng(RANDOM_SEED)
    query_indices = rng.choice(
        len(paths),
        size=QUERY_COUNT,
        replace=False
    )

    print(f"Images: {len(paths)}")
    print(f"Queries: {QUERY_COUNT}")
    print(f"Top-K: {TOP_K}")
    print(f"Repetitions: {REPEATS}")
    print(f"HNSW ef_search: {EF_SEARCH}")

    with get_connection() as conn:
        register_vector(conn)

        with conn.cursor() as cursor:
            print("\nBenchmarking exact PostgreSQL...")
            exact_times, exact_results = benchmark_method(
                cursor,
                embeddings,
                paths,
                query_indices,
                "exact"
            )

            print("Benchmarking HNSW...")
            hnsw_times, hnsw_results = benchmark_method(
                cursor,
                embeddings,
                paths,
                query_indices,
                "hnsw"
            )

    recalls = calculate_recall(
        exact_results,
        hnsw_results
    )

    print("\n========== LATENCY RESULTS ==========")
    print_statistics("EXACT POSTGRESQL", exact_times)
    print_statistics("HNSW POSTGRESQL", hnsw_times)

    exact_avg = mean(exact_times)
    hnsw_avg = mean(hnsw_times)

    print("\n========== QUALITY RESULTS ==========")
    print(f"Mean Recall@10: {mean(recalls) * 100:.2f}%")
    print(f"Minimum Recall@10: {min(recalls) * 100:.2f}%")
    print(f"Maximum Recall@10: {max(recalls) * 100:.2f}%")

    print("\n========== SPEED COMPARISON ==========")
    print(f"Exact average: {exact_avg:.3f} ms")
    print(f"HNSW average: {hnsw_avg:.3f} ms")
    print(f"Speed improvement: {exact_avg / hnsw_avg:.2f}x")


if __name__ == "__main__":
    main()
