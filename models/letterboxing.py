
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from models.embedding import CLIPEmbedder

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "dataset" / "dataset"
PROCESSED = ROOT / "data" / "processed"

PATHS_FILE = PROCESSED / "image_paths_500.json"
METADATA_FILE = PROCESSED / "metadata_500.json"
BASELINE_FILE = PROCESSED / "baseline_500_results.json"

EMBEDDINGS_FILE = PROCESSED / "embeddings_500_letterbox.npy"
OUTPUT_FILE = PROCESSED / "letterbox_500_results.json"

BATCH_SIZE = 32
IMAGE_SIZE = (224, 224)


def load_image(path):
    with Image.open(path) as image:
        image = image.convert("RGB")

    return ImageOps.pad(
        image,
        IMAGE_SIZE,
        method=Image.Resampling.LANCZOS,
        color=(255, 255, 255),
        centering=(0.5, 0.5),
    )


def build_embeddings(embedder, paths):
    vectors = []

    for start in range(0, len(paths), BATCH_SIZE):
        batch_paths = paths[start:start + BATCH_SIZE]

        images = [
            load_image(DATASET / relative_path)
            for relative_path in batch_paths
        ]

        batch_vectors = embedder.encode_images(
            images,
            batch_size=BATCH_SIZE,
        )

        vectors.append(batch_vectors)

        print(
            f"Embedded {min(start + len(images), len(paths))}"
            f"/{len(paths)}"
        )

    return np.concatenate(vectors).astype(np.float32)


def evaluate(embeddings, paths, metadata, baseline):
    path_to_index = {
        path: index for index, path in enumerate(paths)
    }

    evaluations = []

    for query in baseline:
        query_index = path_to_index[query["query_path"]]
        query_vector = embeddings[query_index]

        scores = embeddings @ query_vector
        scores[query_index] = -np.inf

        top_indices = np.argsort(-scores)[:10]

        results = []

        for index in top_indices:
            index = int(index)

            results.append({
                "image_path": paths[index],
                "category": metadata[index]["category"],
                "subcategory": metadata[index]["subcategory"],
                "brand": metadata[index]["brand"],
                "similarity": round(float(scores[index]), 6),
            })

        evaluations.append({
            "query_number": query["query_number"],
            "query_path": query["query_path"],
            "query_metadata": query["query_metadata"],
            "results": results,
        })

    return evaluations


def calculate_metrics(evaluations):
    for k in (5, 10):
        category = 0
        subcategory = 0
        brand = 0
        total = 0

        for evaluation in evaluations:
            query = evaluation["query_metadata"]

            for result in evaluation["results"][:k]:
                total += 1

                category += (
                    result["category"] == query["category"]
                )

                subcategory += (
                    result["category"] == query["category"]
                    and result["subcategory"] == query["subcategory"]
                )

                brand += (
                    result["category"] == query["category"]
                    and result["brand"] == query["brand"]
                )

        print(f"\nLetterbox consistency @{k}")
        print(f"Category:    {category / total:.2%}")
        print(f"Subcategory: {subcategory / total:.2%}")
        print(f"Brand:       {brand / total:.2%}")


def main():
    paths = json.loads(PATHS_FILE.read_text(encoding="utf-8"))
    metadata = json.loads(METADATA_FILE.read_text(encoding="utf-8"))
    baseline = json.loads(BASELINE_FILE.read_text(encoding="utf-8"))

    if not (len(paths) == len(metadata) == 500):
        raise ValueError("Unexpected experimental dataset dimensions.")

    print("Loading CLIP model...")
    embedder = CLIPEmbedder()

    print("\nBuilding letterbox embeddings...")
    embeddings = build_embeddings(embedder, paths)

    norms = np.linalg.norm(embeddings, axis=1)

    if not np.allclose(norms, 1.0, atol=1e-5):
        raise ValueError("Embeddings are not normalized.")

    np.save(EMBEDDINGS_FILE, embeddings)

    print("\nEvaluating the same 20 baseline queries...")
    evaluations = evaluate(
        embeddings,
        paths,
        metadata,
        baseline,
    )

    OUTPUT_FILE.write_text(
        json.dumps(evaluations, indent=4),
        encoding="utf-8",
    )

    calculate_metrics(evaluations)

    print("\nLetterbox embeddings:", embeddings.shape)
    print("Saved embeddings:", EMBEDDINGS_FILE)
    print("Saved results:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
