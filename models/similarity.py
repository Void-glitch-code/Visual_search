import json
import sys
from pathlib import Path

import numpy as np

try:
    from models.embedding import CLIPEmbedder  # python -m ML.similarity (from root)
except ImportError:
    from embedding import CLIPEmbedder  # python ML/similarity.py

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
EMB_FILE = PROCESSED_DIR / "embeddings.npy"
PATHS_FILE = PROCESSED_DIR / "image_paths.json"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
DATASET_DIR=ROOT / "data" / "dataset" / "dataset"


def list_images(raw_dir: Path = RAW_DIR) -> list[str]:
    """Image paths relative to raw_dir, sorted, as posix strings."""
    return sorted(
        p.relative_to(raw_dir).as_posix()
        for p in raw_dir.rglob("*")
        if p.suffix.lower() in IMAGE_EXTS
    )


def build_index(embedder: CLIPEmbedder, raw_dir: Path = RAW_DIR):
    """Embed every image in raw_dir. Returns (paths, matrix of shape (N, dim))."""
    rel_paths = list_images(raw_dir)
    valid, vectors = [], []

    for i, rel in enumerate(rel_paths, 1):
        try:
            vectors.append(embedder.encode_image(raw_dir / rel))
            valid.append(rel)
        except Exception as exc:  # corrupt or unsupported file
            print(f"skipped {rel}: {exc}")
        if i % 100 == 0:
            print(f"embedded {i}/{len(rel_paths)}")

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


def search(
    query_vec: np.ndarray,
    matrix: np.ndarray,
    k: int = 5,
    exclude: int | None = None,
):
    """Top-k (index, score). Vectors are L2-normalized, so dot product = cosine."""
    scores = matrix @ query_vec
    if exclude is not None:
        scores[exclude] = -np.inf
    top = np.argsort(-scores)[:k]
    return [(int(i), float(scores[i])) for i in top]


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


