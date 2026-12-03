
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np

from ML.embedding import CLIPEmbedder


ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "data" / "processed"
DATASET_DIR = ROOT / "data" / "dataset" / "dataset"

EMBEDDINGS_FILE = PROCESSED_DIR / "embeddings_full.npy"
PATHS_FILE = PROCESSED_DIR / "image_paths_full.json"
METADATA_FILE = PROCESSED_DIR / "metadata_full.json"
OUTPUT_FILE = PROCESSED_DIR / "retrieval_evaluation.json"

QUERIES_PER_CATEGORY = 5
TOP_K = 10
RANDOM_SEED = 42


def load_index():
    embeddings = np.load(EMBEDDINGS_FILE, mmap_mode="r")

    with open(PATHS_FILE, "r", encoding="utf-8") as file:
        paths = json.load(file)

    with open(METADATA_FILE, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    if not (len(embeddings) == len(paths) == len(metadata)):
        raise ValueError("Embeddings, paths and metadata are not aligned.")

    return embeddings, paths, metadata


def select_queries(metadata):
    category_indices = defaultdict(list)

    for index, item in enumerate(metadata):
        category_indices[item["category"]].append(index)

    rng = random.Random(RANDOM_SEED)
    selected = []

    for category in sorted(category_indices):
        indices = category_indices[category]

        if len(indices) < QUERIES_PER_CATEGORY:
            raise ValueError(f"Not enough images in category: {category}")

        selected.extend(
            (category, index)
            for index in rng.sample(indices, QUERIES_PER_CATEGORY)
        )

    return selected


def retrieve(query_embedding, embeddings, paths, metadata, query_index):
    scores = np.asarray(embeddings @ query_embedding).reshape(-1)

    # Exclude the query image itself.
    scores[query_index] = -np.inf

    top_indices = np.argsort(-scores)[:TOP_K]

    results = []

    for index in top_indices:
        results.append({
            "image_path": paths[int(index)],
            "category": metadata[int(index)]["category"],
            "subcategory": metadata[int(index)]["subcategory"],
            "brand": metadata[int(index)]["brand"],
            "similarity": round(float(scores[index]), 5),
        })

    return results


def main():
    embeddings, paths, metadata = load_index()

    print(f"Loaded index: {embeddings.shape}")
    print(f"Loading CLIP model...")

    embedder = CLIPEmbedder()
    queries = select_queries(metadata)

    evaluation_results = []

    for count, (category, query_index) in enumerate(queries, start=1):
        query_path = paths[query_index]
        absolute_query_path = DATASET_DIR / query_path

        query_embedding = embedder.encode_image(absolute_query_path)

        results = retrieve(
            query_embedding,
            embeddings,
            paths,
            metadata,
            query_index,
        )

        record = {
            "query_number": count,
            "query_category": category,
            "query_path": query_path,
            "results": results,
        }

        evaluation_results.append(record)

        print(f"\n[{count}/{len(queries)}] Query category: {category}")
        print(f"Query image: {query_path}")

        for rank, result in enumerate(results[:5], start=1):
            print(
                f"  {rank}. [{result['similarity']:.5f}] "
                f"{result['category']} / "
                f"{result['subcategory']} / "
                f"{result['brand']}"
            )

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(evaluation_results, file, indent=4)

    print("\nRetrieval evaluation complete.")
    print(f"Queries evaluated: {len(evaluation_results)}")
    print(f"Results saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
