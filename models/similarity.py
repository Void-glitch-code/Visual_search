import json
import sys
from pathlib import Path

import numpy as np

try:
    from models.embedding import CLIPEmbedder  # python -m ML.similarity (from root)
except ImportError:
    from embedding import CLIPEmbedder  # python ML/similarity.py

ROOT = Path(__file__).resolve().parents[1]

DATA_ROOT = ROOT / "Image&Data"

RAW_DIR = DATA_ROOT / "raw"
PROCESSED_DIR = DATA_ROOT / "processed"

EMB_FILE = PROCESSED_DIR / "embeddings.npy"
PATHS_FILE = PROCESSED_DIR / "image_paths.json"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}

DATASET_DIR = DATA_ROOT / "dataset" / "dataset"


def list_images(raw_dir: Path = RAW_DIR) -> list[str]:
    """Image paths relative to raw_dir, sorted, as posix strings."""
    return sorted(
        p.relative_to(raw_dir).as_posix()
        for p in raw_dir.rglob("*")
        if p.suffix.lower() in IMAGE_EXTS
    )


def build_index(embedder, raw_dir=RAW_DIR):
    rel_paths = list_images(raw_dir)

    if not rel_paths:
        raise ValueError(f"No supported images found in: {raw_dir}")

    valid, vectors = [], []

    for i, rel in enumerate(rel_paths, 1):
        try:
            embedding = embedder.encode_image(raw_dir / rel)
            vectors.append(embedding)
            valid.append(rel)

        except Exception as exc:
            print(f"Skipped {rel}: {exc}")

        if i % 100 == 0:
            print(f"Processed {i}/{len(rel_paths)} images")

    if not vectors:
        raise ValueError(
            f"No valid image embeddings could be generated from: {raw_dir}"
        )

    return valid, np.stack(vectors).astype(np.float32)


def load_or_build_index(embedder: CLIPEmbedder):
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    current = list_images()

    if EMB_FILE.exists() and PATHS_FILE.exists():
        cached = json.loads(PATHS_FILE.read_text())
        if cached == current:
            return cached, np.load(EMB_FILE)

    paths, matrix = build_index(embedder)
    np.save(EMB_FILE, matrix)
    PATHS_FILE.write_text(json.dumps(paths))
    return paths, matrix


def search(query_vec, matrix, k=5, exclude=None):
    query_vec = np.asarray(query_vec, dtype=np.float32)
    matrix = np.asarray(matrix, dtype=np.float32)

    if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
        raise ValueError("k must be a positive integer")

    if query_vec.ndim != 1:
        raise ValueError("query_vec must be a one-dimensional vector")

    if matrix.ndim != 2:
        raise ValueError("matrix must be a two-dimensional array")

    if matrix.shape[0] == 0:
        raise ValueError("Cannot search an empty embedding matrix")

    if matrix.shape[1] == 0 or query_vec.shape[0] != matrix.shape[1]:
        raise ValueError("Query and embedding dimensions must match")

    if not np.isfinite(query_vec).all() or not np.isfinite(matrix).all():
        raise ValueError("Embeddings must contain only finite values")

    scores = matrix @ query_vec

    if exclude is not None:
        if not isinstance(exclude, int) or isinstance(exclude, bool):
            raise ValueError("exclude must be an integer index")

        if exclude < 0 or exclude >= len(scores):
            raise ValueError("exclude index is out of range")

        scores[exclude] = -np.inf

    top = np.argsort(-scores)[:k]

    return [
        (int(i), float(scores[i]))
        for i in top
        if np.isfinite(scores[i])
    ]


def extract_metadata(image_path: Path, dataset_root: Path) -> dict:
    relative_path = image_path.relative_to(dataset_root)
    parts = relative_path.parts

    return {
        "image_path": relative_path.as_posix(),
        "category": parts[0] if len(parts) > 0 else None,
        "subcategory": parts[1] if len(parts) > 1 else None,
        "brand": parts[2] if len(parts) > 2 else None,
    }

if __name__ == "__main__":
    sample = next(DATASET_DIR.rglob("*.jpg"))

    metadata = extract_metadata(sample, DATASET_DIR)

    print("\nSample image metadata:")
    print(json.dumps(metadata, indent=4))




