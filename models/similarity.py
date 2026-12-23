
import hashlib
import json
from pathlib import Path

import numpy as np

try:
    from models.embedding import CLIPEmbedder, ImageLoadError
except ImportError:
    from embedding import CLIPEmbedder, ImageLoadError


ROOT = Path(__file__).resolve().parents[1]

DATA_ROOT = ROOT / "Image&Data"

RAW_DIR = DATA_ROOT / "raw"
PROCESSED_DIR = DATA_ROOT / "processed"

EMB_FILE = PROCESSED_DIR / "embeddings.npy"
PATHS_FILE = PROCESSED_DIR / "image_paths.json"
MANIFEST_FILE = PROCESSED_DIR / "similarity_manifest.json"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}

DATASET_DIR = DATA_ROOT / "dataset" / "dataset"


# ---------------------------------------------------------
# Dataset utilities
# ---------------------------------------------------------

def list_images(raw_dir: Path = RAW_DIR) -> list[str]:
    """Return sorted image paths relative to raw_dir."""

    if not raw_dir.exists():
        raise RuntimeError(f"Image directory does not exist: {raw_dir}")

    return sorted(
        p.relative_to(raw_dir).as_posix()
        for p in raw_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )


def get_dataset_hash(raw_dir: Path, relative_paths: list[str]) -> str:
    """Create a content-aware fingerprint of the dataset."""

    digest = hashlib.sha256()

    for relative_path in relative_paths:
        path = raw_dir / relative_path

        digest.update(relative_path.encode("utf-8"))
        digest.update(b"\0")

        with path.open("rb") as file:
            while True:
                chunk = file.read(1024 * 1024)

                if not chunk:
                    break

                digest.update(chunk)

        digest.update(b"\0")

    return digest.hexdigest()


# ---------------------------------------------------------
# Embedding validation
# ---------------------------------------------------------

def validate_embedding_matrix(
    matrix: np.ndarray,
    expected_rows: int | None = None,
    expected_dimension: int | None = None,
):
    """Validate embedding shape, numerical stability and normalization."""

    if not isinstance(matrix, np.ndarray):
        raise TypeError("Embeddings must be a NumPy array.")

    if matrix.dtype != np.float32:
        raise ValueError("Embeddings must have dtype float32.")

    if matrix.ndim != 2:
        raise ValueError("Embedding matrix must be two-dimensional.")

    if expected_rows is not None and matrix.shape[0] != expected_rows:
        raise ValueError("Unexpected number of embedding rows.")

    if expected_dimension is not None:
        if matrix.shape[1] != expected_dimension:
            raise ValueError("Unexpected embedding dimension.")

    if matrix.shape[1] == 0:
        raise ValueError("Embedding dimension cannot be zero.")

    if not np.isfinite(matrix).all():
        raise ValueError("Embeddings contain NaN or infinite values.")

    if matrix.shape[0] == 0:
        raise ValueError("Embedding matrix cannot be empty.")

    norms = np.linalg.norm(matrix, axis=1)

    if np.any(norms <= 0):
        raise ValueError("Embeddings contain zero-length vectors.")

    if not np.allclose(norms, 1.0, atol=1e-4):
        raise ValueError("Embeddings must be L2-normalized.")


# ---------------------------------------------------------
# Index construction
# ---------------------------------------------------------

def build_index(embedder, raw_dir=RAW_DIR):
    """Generate and validate image embeddings."""

    rel_paths = list_images(raw_dir)

    if not rel_paths:
        raise ValueError(
            f"No supported images found in: {raw_dir}"
        )

    valid_paths = []
    vectors = []

    for i, relative_path in enumerate(rel_paths, 1):
        image_path = raw_dir / relative_path

        try:
            embedding = embedder.encode_image(image_path)

        except ImageLoadError as exc:
            print(f"Skipped invalid image {relative_path}: {exc}")
            continue

        # Unexpected model, processor and CUDA errors propagate.
        embedding = np.asarray(embedding, dtype=np.float32)

        if embedding.ndim != 1:
            raise ValueError(
                f"Invalid embedding shape for {relative_path}: "
                f"{embedding.shape}"
            )

        validate_embedding_matrix(
            embedding.reshape(1, -1),
            expected_rows=1,
        )

        if vectors and embedding.shape != vectors[0].shape:
            raise ValueError(
                "Inconsistent embedding dimensions encountered."
            )

        vectors.append(embedding)
        valid_paths.append(relative_path)

        if i % 100 == 0:
            print(f"Processed {i}/{len(rel_paths)} images")

    if not vectors:
        raise ValueError(
            f"No valid image embeddings could be generated from: {raw_dir}"
        )

    matrix = np.stack(vectors).astype(np.float32, copy=False)

    validate_embedding_matrix(
        matrix,
        expected_rows=len(valid_paths),
        expected_dimension=embedder.dim,
    )

    return valid_paths, matrix


# ---------------------------------------------------------
# Cache management
# ---------------------------------------------------------

def load_or_build_index(embedder: CLIPEmbedder):
    """
    Load a valid cached index or rebuild it.

    The cache is invalidated if image paths or image contents change.
    """

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    current_paths = list_images()
    if not current_paths:
        raise ValueError(f"No supported images found in: {RAW_DIR}")

    dataset_hash = get_dataset_hash(RAW_DIR, current_paths)

    if (
        EMB_FILE.exists()
        and PATHS_FILE.exists()
        and MANIFEST_FILE.exists()
    ):
        try:
            cached_paths = json.loads(
                PATHS_FILE.read_text(encoding="utf-8")
            )

            manifest = json.loads(
                MANIFEST_FILE.read_text(encoding="utf-8")
            )

            if (
                cached_paths == current_paths
                and manifest.get("dataset_hash") == dataset_hash
                and manifest.get("embedding_dimension") == embedder.dim
                and manifest.get("model_name") == embedder.MODEL_NAME
            ):
                matrix = np.load(EMB_FILE, allow_pickle=False)

                validate_embedding_matrix(
                    matrix,
                    expected_rows=len(cached_paths),
                    expected_dimension=embedder.dim,
                )

                print("Loaded validated embedding cache.")
                return cached_paths, matrix

        except (
            OSError,
            ValueError,
            TypeError,
            json.JSONDecodeError,
        ):
            print("Existing cache is invalid. Rebuilding index.")

    paths, matrix = build_index(embedder)

    # Write artifacts only after successful embedding validation.
    np.save(EMB_FILE, matrix)

    PATHS_FILE.write_text(
        json.dumps(paths, indent=2),
        encoding="utf-8",
    )

    manifest = {
        "dataset_hash": dataset_hash,
        "embedding_dimension": embedder.dim,
        "model_name": embedder.MODEL_NAME,
        "total_images": len(current_paths),
        "valid_images": len(paths),
    }

    MANIFEST_FILE.write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    print("Embedding index generated.")
    print("Valid images:", len(paths))
    print("Embedding shape:", matrix.shape)

    return paths, matrix


# ---------------------------------------------------------
# Similarity search
# ---------------------------------------------------------

def search(query_vec, matrix, k=5, exclude=None):
    """
    Return the top-k cosine similarity matches.

    Both query and indexed embeddings must be L2-normalized.
    """

    if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
        raise ValueError("k must be a positive integer.")

    query_vec = np.asarray(query_vec, dtype=np.float32)
    matrix = np.asarray(matrix, dtype=np.float32)

    if query_vec.ndim != 1:
        raise ValueError(
            "query_vec must be a one-dimensional vector."
        )

    if matrix.ndim != 2:
        raise ValueError(
            "matrix must be a two-dimensional array."
        )

    if matrix.shape[0] == 0:
        raise ValueError(
            "Cannot search an empty embedding matrix."
        )

    if matrix.shape[1] == 0:
        raise ValueError("Embedding dimension cannot be zero.")

    if query_vec.shape[0] != matrix.shape[1]:
        raise ValueError(
            "Query and embedding dimensions must match."
        )

    if not np.isfinite(query_vec).all():
        raise ValueError("Query contains NaN or infinite values.")

    if not np.isfinite(matrix).all():
        raise ValueError("Matrix contains NaN or infinite values.")

    query_norm = np.linalg.norm(query_vec)

    if query_norm <= 0:
        raise ValueError("Query vector cannot be zero.")

    if not np.isclose(query_norm, 1.0, atol=1e-4):
        raise ValueError("Query vector must be L2-normalized.")

    matrix_norms = np.linalg.norm(matrix, axis=1)

    if np.any(matrix_norms <= 0):
        raise ValueError("Matrix contains zero-length vectors.")

    if not np.allclose(matrix_norms, 1.0, atol=1e-4):
        raise ValueError("Matrix must contain L2-normalized vectors.")

    scores = matrix @ query_vec

    if exclude is not None:
        if not isinstance(exclude, int) or isinstance(exclude, bool):
            raise ValueError("exclude must be an integer index.")

        if exclude < 0 or exclude >= len(scores):
            raise ValueError("exclude index is out of range.")

        scores[exclude] = -np.inf

    available = np.count_nonzero(np.isfinite(scores))
    result_count = min(k, available)

    if result_count == 0:
        return []

    # Partial selection avoids sorting the entire score array.
    candidate_indices = np.argpartition(
        -scores,
        result_count - 1,
    )[:result_count]

    # Sort selected candidates by descending similarity.
    ordered_indices = candidate_indices[
        np.argsort(-scores[candidate_indices])
    ]

    return [
        (int(index), float(scores[index]))
        for index in ordered_indices
    ]


# ---------------------------------------------------------
# Metadata
# ---------------------------------------------------------

def extract_metadata(image_path: Path, dataset_root: Path) -> dict:
    """Extract category, subcategory and brand from directory structure."""

    relative_path = image_path.relative_to(dataset_root)
    parts = relative_path.parts

    return {
        "image_path": relative_path.as_posix(),
        "category": parts[0] if len(parts) > 0 else None,
        "subcategory": parts[1] if len(parts) > 1 else None,
        "brand": parts[2] if len(parts) > 2 else None,
    }


if __name__ == "__main__":
    if not DATASET_DIR.exists():
        raise RuntimeError(
            f"Dataset directory does not exist: {DATASET_DIR}"
        )

    samples = sorted(
        path
        for path in DATASET_DIR.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTS
    )

    if not samples:
        raise RuntimeError("No sample images found.")

    metadata = extract_metadata(samples[0], DATASET_DIR)

    print("\nSample image metadata:")
    print(json.dumps(metadata, indent=4))
