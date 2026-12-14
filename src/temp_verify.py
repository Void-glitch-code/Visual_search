import json
from collections import Counter

import numpy as np

from src.config import PROCESSED_DIR


def main():
    embeddings = np.load(PROCESSED_DIR / "embeddings_500.npy")

    paths = json.loads(
        (PROCESSED_DIR / "image_paths_500.json").read_text(encoding="utf-8")
    )

    metadata = json.loads(
        (PROCESSED_DIR / "metadata_500.json").read_text(encoding="utf-8")
    )

    print("Embedding shape:", embeddings.shape)
    print("Data type:", embeddings.dtype)
    print("Number of paths:", len(paths))
    print("Number of metadata records:", len(metadata))

    norms = np.linalg.norm(embeddings, axis=1)

    print("Minimum norm:", norms.min())
    print("Maximum norm:", norms.max())
    print("All finite:", np.isfinite(embeddings).all())

    print(
        "Category distribution:",
        Counter(item["category"] for item in metadata)
    )


if __name__ == "__main__":
    main()