import json
import numpy as np
from pathlib import Path

processed = Path("data/processed")

embeddings = np.load(processed / "embeddings_500.npy")
paths = json.loads((processed / "image_paths_500.json").read_text())
metadata = json.loads((processed / "metadata_500.json").read_text())

print("Embedding shape:", embeddings.shape)
print("Data type:", embeddings.dtype)
print("Number of paths:", len(paths))
print("Number of metadata records:", len(metadata))

norms = np.linalg.norm(embeddings, axis=1)

print("Minimum norm:", norms.min())
print("Maximum norm:", norms.max())
print("All finite:", np.isfinite(embeddings).all())

from collections import Counter

print("Category distribution:", Counter(
    item["category"] for item in metadata
))