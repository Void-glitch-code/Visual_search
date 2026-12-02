import json
import sys
from pathlib import Path

import numpy as np

try:
    from ML.embedding import CLIPEmbedder  # python -m ML.similarity (from root)
except ImportError:
    from embedding import CLIPEmbedder  # python ML/similarity.py

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
EMB_FILE = PROCESSED_DIR / "embeddings.npy"
PATHS_FILE = PROCESSED_DIR / "image_paths.json"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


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


if __name__ == "__main__":
    embedder = CLIPEmbedder()
    paths, matrix = load_or_build_index(embedder)

    if len(sys.argv) > 1:
        query_path = Path(sys.argv[1])
    else:
        query_path = RAW_DIR / paths[0]  # demo: first image in the dataset
    k = int(sys.argv[2]) if len(sys.argv) > 2 else 5

    # If the query is itself in the dataset, drop it from its own results.
    exclude = None
    try:
        rel = query_path.resolve().relative_to(RAW_DIR.resolve()).as_posix()
        exclude = paths.index(rel) if rel in paths else None
    except ValueError:
        pass

    query_vec = embedder.encode_image(query_path)
    print(f"\nQuery: {query_path}  |  indexed: {len(paths)} images\n")
    for idx, score in search(query_vec, matrix, k, exclude):
        print(f"{score:.3f}  {paths[idx]}")