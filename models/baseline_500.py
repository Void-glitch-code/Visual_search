
import json
import random
from pathlib import Path
from collections import defaultdict

import numpy as np

from models.similarity import search

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"

EMBEDDINGS_FILE = PROCESSED / "embeddings_500.npy"
PATHS_FILE = PROCESSED / "image_paths_500.json"
METADATA_FILE = PROCESSED / "metadata_500.json"
OUTPUT_FILE = PROCESSED / "baseline_500_results.json"

SEED = 42
QUERIES_PER_CATEGORY = 5


def load_data():
    embeddings = np.load(EMBEDDINGS_FILE)

    paths = json.loads(PATHS_FILE.read_text(encoding="utf-8"))
    metadata = json.loads(METADATA_FILE.read_text(encoding="utf-8"))

    if not (len(embeddings) == len(paths) == len(metadata)):
        raise ValueError("Index files are not aligned.")

    return embeddings, paths, metadata


def select_queries(metadata):
    categories = defaultdict(list)

    for index, item in enumerate(metadata):
        categories[item["category"]].append(index)

    rng = random.Random(SEED)
    queries = []

    for category in sorted(categories):
        selected = rng.sample(
            categories[category],
            QUERIES_PER_CATEGORY
        )

        queries.extend(selected)

    return queries


def main():
    embeddings, paths, metadata = load_data()

    queries = select_queries(metadata)
    evaluations = []

    print("Experimental baseline:", embeddings.shape)

    for number, index in enumerate(queries, start=1):

        results = search(
            query_vec=embeddings[index],
            matrix=embeddings,
            k=10,
            exclude=index
        )

        retrieved = []

        for result_index, score in results:
            retrieved.append({
                "image_path": paths[result_index],
                "category": metadata[result_index]["category"],
                "subcategory": metadata[result_index]["subcategory"],
                "brand": metadata[result_index]["brand"],
                "similarity": round(score, 6)
            })

        evaluations.append({
            "query_number": number,
            "query_path": paths[index],
            "query_metadata": metadata[index],
            "results": retrieved
        })

        print(
            f"[{number}/20] "
            f"{metadata[index]['category']}: "
            f"{paths[index]}"
        )

    for k in (5, 10):
        category_matches = 0
        subcategory_matches = 0
        brand_matches = 0
        total = 0

        for evaluation in evaluations:
            query = evaluation["query_metadata"]

            for result in evaluation["results"][:k]:
                total += 1

                category_matches += (
                    result["category"] == query["category"]
                )

                subcategory_matches += (
                    result["category"] == query["category"]
                    and result["subcategory"] == query["subcategory"]
                )

                brand_matches += (
                    result["category"] == query["category"]
                    and result["brand"] == query["brand"]
                )

        print(f"\nMetadata consistency @{k}")
        print(f"Category: {category_matches / total:.2%}")
        print(f"Subcategory: {subcategory_matches / total:.2%}")
        print(f"Brand: {brand_matches / total:.2%}")

    OUTPUT_FILE.write_text(
        json.dumps(evaluations, indent=4),
        encoding="utf-8"
    )

    print("\nSaved:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
