
import json
import time
import numpy as np

from statistics import mean, median
from pgvector import Vector
from pgvector.psycopg import register_vector

from database.connections import get_connection
from src.config import PROCESSED_DIR


# ============================================================
# CONFIGURATION
# ============================================================

EMBEDDINGS_FILE = PROCESSED_DIR / "embeddings_full.npy"
PATHS_FILE = PROCESSED_DIR / "image_paths_full.json"

TOP_K = 10
QUERY_COUNT = 100
REPEATS = 3
WARMUP_RUNS = 2
RANDOM_SEED = 42

EF_SEARCH_VALUES = (40, 80, 120, 200)

SQL = """
SELECT image_path
FROM image_embeddings
WHERE image_path != %s
ORDER BY embedding <=> %s
LIMIT %s;
"""


# ============================================================
# DATA LOADING AND VALIDATION
# ============================================================

def load_index():
    if not EMBEDDINGS_FILE.exists():
        raise FileNotFoundError(EMBEDDINGS_FILE)

    if not PATHS_FILE.exists():
        raise FileNotFoundError(PATHS_FILE)

    embeddings = np.load(EMBEDDINGS_FILE, mmap_mode="r")

    with open(PATHS_FILE, "r", encoding="utf-8") as file:
        paths = json.load(file)

    if embeddings.ndim != 2 or embeddings.shape[1] != 512:
        raise ValueError("Expected an embedding matrix of shape (N, 512).")

    if len(embeddings) != len(paths):
        raise ValueError("Embedding and path counts do not match.")

    if len(set(paths)) != len(paths):
        raise ValueError("Duplicate image paths detected.")

    if len(paths) < QUERY_COUNT:
        raise ValueError("Not enough images for the requested queries.")

    return embeddings, paths


# ============================================================
# QUERY EXECUTION
# ============================================================

def configure_method(cursor, method):
    if method == "exact":
        cursor.execute("SET enable_indexscan = off;")
        cursor.execute("SET enable_bitmapscan = off;")
        cursor.execute("SET enable_seqscan = on;")

    elif method.startswith("hnsw_"):
        ef_search = int(method.split("_")[1])

        cursor.execute("SET enable_indexscan = on;")
        cursor.execute("SET enable_bitmapscan = off;")
        cursor.execute("SET enable_seqscan = off;")
        cursor.execute(f"SET hnsw.ef_search = {ef_search};")

    else:
        raise ValueError(f"Unknown benchmark method: {method}")


def run_query(cursor, path, vector):
    cursor.execute(SQL, (path, vector, TOP_K))
    return [row[0] for row in cursor.fetchall()]


def execute_measured_query(
    cursor,
    method,
    path,
    vector
):
    configure_method(cursor, method)

    start = time.perf_counter()

    results = run_query(cursor, path, vector)

    elapsed_ms = (time.perf_counter() - start) * 1000

    if len(results) != TOP_K:
        raise RuntimeError(
            f"{method}: expected {TOP_K} results, got {len(results)}"
        )

    return elapsed_ms, results


# ============================================================
# STATISTICS
# ============================================================

def calculate_recall(exact_results, approximate_results):
    recalls = []
    mismatches = []

    for query_index, exact_paths in exact_results.items():
        approximate_paths = approximate_results[query_index]

        overlap = len(set(exact_paths) & set(approximate_paths))
        recall = overlap / TOP_K

        recalls.append(recall)

        if overlap != TOP_K:
            mismatches.append({
                "query_index": query_index,
                "matched": overlap,
                "missing": list(
                    set(exact_paths) - set(approximate_paths)
                ),
                "unexpected": list(
                    set(approximate_paths) - set(exact_paths)
                )
            })

    return recalls, mismatches


def print_statistics(name, timings):
    print(f"\n{name}")
    print("-" * 42)
    print(f"Runs:    {len(timings)}")
    print(f"Mean:    {mean(timings):.3f} ms")
    print(f"Median:  {median(timings):.3f} ms")
    print(f"P95:     {np.percentile(timings, 95):.3f} ms")
    print(f"Minimum: {min(timings):.3f} ms")
    print(f"Maximum: {max(timings):.3f} ms")


# ============================================================
# BENCHMARK
# ============================================================

def main():
    embeddings, paths = load_index()

    rng = np.random.default_rng(RANDOM_SEED)

    query_indices = rng.choice(
        len(paths),
        size=QUERY_COUNT,
        replace=False
    )

    methods = ["exact"] + [
        f"hnsw_{value}" for value in EF_SEARCH_VALUES
    ]

    timings = {method: [] for method in methods}

    exact_results = {}
    hnsw_results = {
        method: {} for method in methods if method != "exact"
    }

    query_vectors = {}

    for index in query_indices:
        query_vectors[index] = Vector(
            np.asarray(embeddings[index], dtype=np.float32).tolist()
        )

    print("=" * 55)
    print("VISUAL SEARCH: EXACT VS HNSW BENCHMARK")
    print("=" * 55)
    print(f"Dataset size: {len(paths)}")
    print(f"Embedding dimensions: {embeddings.shape[1]}")
    print(f"Query count: {QUERY_COUNT}")
    print(f"Top-K: {TOP_K}")
    print(f"Repetitions: {REPEATS}")
    print(f"Warm-up runs: {WARMUP_RUNS}")
    print(f"EF_SEARCH values: {EF_SEARCH_VALUES}")

    with get_connection() as conn:
        register_vector(conn)

        with conn.cursor() as cursor:

            # Verify database size.
            cursor.execute(
                "SELECT COUNT(*) FROM image_embeddings;"
            )
            db_count = cursor.fetchone()[0]

            if db_count != len(paths):
                raise RuntimeError(
                    f"Database/index mismatch: "
                    f"{db_count} database rows vs {len(paths)} local paths."
                )

            print(f"\nDatabase rows verified: {db_count}")

            # ------------------------------------------------
            # WARM-UP
            # ------------------------------------------------

            print("\nRunning warm-up queries...")

            for index in query_indices[:WARMUP_RUNS]:
                path = paths[index]
                vector = query_vectors[index]

                for method in methods:
                    configure_method(cursor, method)
                    results = run_query(cursor, path, vector)

                    if len(results) != TOP_K:
                        raise RuntimeError(
                            f"Warm-up failed for {method}: "
                            f"expected {TOP_K}, got {len(results)}"
                        )

            # ------------------------------------------------
            # MEASUREMENTS
            # ------------------------------------------------

            print("\nStarting measured benchmark...")

            for query_number, index in enumerate(query_indices, start=1):
                path = paths[index]
                vector = query_vectors[index]

                print(
                    f"Query {query_number}/{QUERY_COUNT}: {path}"
                )

                for repetition in range(REPEATS):

                    # Randomise method order to reduce systematic
                    # measurement-order bias.
                    execution_order = list(
                        rng.permutation(methods)
                    )

                    for method in execution_order:
                        elapsed_ms, results = execute_measured_query(
                            cursor,
                            method,
                            path,
                            vector
                        )

                        timings[method].append(elapsed_ms)

                        # Save one result set per query for recall.
                        if repetition == 0:
                            if method == "exact":
                                exact_results[index] = results
                            else:
                                hnsw_results[method][index] = results

    # ========================================================
    # RESULTS
    # ========================================================

        print("\n" + "=" * 65)
    print("RETRIEVAL QUALITY AND SPEED")
    print("=" * 65)
    exact_average=mean(timings["exact"])

    print(
        f"\n{'Method':<15}"
        f"{'Recall@10':>13}"
        f"{'Mean (ms)':>13}"
        f"{'Speedup':>12}"
    )

    print("-" * 53)

    for method in methods:

        if method == "exact":
            print(
                f"{'EXACT':<15}"
                f"{100.0:>12.2f}%"
                f"{mean(timings[method]):>13.3f}"
                f"{1.0:>11.2f}x"
            )
            continue

        recalls, mismatches = calculate_recall(
            exact_results,
            hnsw_results[method]
        )

        average_latency = mean(timings[method])
        speedup = exact_average / average_latency

        print(
            f"{method.upper():<15}"
            f"{mean(recalls) * 100:>12.2f}%"
            f"{average_latency:>13.3f}"
            f"{speedup:>11.2f}x"
        )

        print(f"  Minimum Recall@10: {min(recalls) * 100:.2f}%")
        print(f"  Queries with mismatches: {len(mismatches)}")

        for mismatch in mismatches:
            print(
                f"\n  Query index: {mismatch['query_index']}"
                f"\n  Matched: {mismatch['matched']}/{TOP_K}"
                f"\n  Missing exact results: {mismatch['missing']}"
                f"\n  Unexpected HNSW results: {mismatch['unexpected']}"
            )

    print("\nBenchmark completed successfully.")


if __name__ == "__main__":
    main()
