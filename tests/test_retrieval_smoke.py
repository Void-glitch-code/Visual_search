
import json
from pathlib import Path

from PIL import Image

from models.embedding import CLIPEmbedder
from database.retrieval import search_similar_images


ROOT = Path(__file__).resolve().parents[1]

PATHS_FILE = ROOT / "data/processed/image_paths_full.json"


def main():
    with open(PATHS_FILE, "r", encoding="utf-8") as file:
        paths = json.load(file)
        query_path = Path(paths[0])

    if not query_path.is_absolute():
        query_path = ROOT / "data" / "dataset" / "dataset" / query_path

    if not query_path.exists():
        raise FileNotFoundError(
        f"Dataset image not found: {query_path}"
    )

    

    print("Loading CLIP model...")
    embedder = CLIPEmbedder()

    print(f"Device: {embedder.device}")
    print(f"Query image: {query_path}")

    with Image.open(query_path) as image:
        query_embedding = embedder.encode_image(image.convert("RGB"))

    print(f"Embedding shape: {query_embedding.shape}")

    print("\nSearching PostgreSQL...")
    results = search_similar_images(query_embedding, top_k=10)

    print(f"\nResults returned: {len(results)}")

    for rank, result in enumerate(results, start=1):
        print(
            f"{rank}. {result['image_path']} | "
            f"Category: {result['category']} | "
            f"Similarity: {result['similarity']:.6f}"
        )

    assert len(results) == 10
    assert results[0]["image_path"] == str(paths[0])

    print("\nRETRIEVAL SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
