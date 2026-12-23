
import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np

from models.embedding import CLIPEmbedder, ImageLoadError
from src.config import DATASET_DIR, PROCESSED_DIR


CHECKPOINT_DIR = PROCESSED_DIR / "checkpoints"

BATCH_SIZE = 32
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}

MANIFEST_VERSION = 2

FINAL_ARTIFACTS = (
    "embeddings_full.npy",
    "image_paths_full.json",
    "metadata_full.json",
)


# ---------------------------------------------------------
# Dataset discovery and metadata
# ---------------------------------------------------------

def discover_images():
    """Return supported dataset images in deterministic order."""

    if not DATASET_DIR.exists():
        raise RuntimeError(
            f"Dataset directory does not exist: {DATASET_DIR}"
        )

    return sorted(
        (
            path
            for path in DATASET_DIR.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTS
        ),
        key=lambda path: path.relative_to(DATASET_DIR).as_posix(),
    )


def extract_metadata(image_path):
    """Extract metadata from the relative dataset directory structure."""

    relative_path = image_path.relative_to(DATASET_DIR)
    parts = relative_path.parts

    return {
        "image_path": relative_path.as_posix(),
        "category": parts[0] if len(parts) > 0 else None,
        "subcategory": parts[1] if len(parts) > 1 else None,
        "brand": parts[2] if len(parts) > 2 else None,
    }


def get_dataset_hash(paths):
    """
    Fingerprint image paths and file contents.

    Detects modified, added, removed or renamed images.
    """

    digest = hashlib.sha256()

    for path in paths:
        relative_path = path.relative_to(DATASET_DIR).as_posix()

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
# Atomic file operations
# ---------------------------------------------------------

def _atomic_write_json(path, value):
    """Write JSON to a temporary file and atomically replace the target."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            suffix=".tmp",
            delete=False,
        ) as file:
            temporary_path = Path(file.name)

            json.dump(value, file, indent=2)
            file.flush()
            os.fsync(file.fileno())

        temporary_path.replace(path)

    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def _atomic_save_npz(path, **arrays):
    """Write an NPZ checkpoint atomically."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            suffix=".tmp",
            delete=False,
        ) as file:
            temporary_path = Path(file.name)

            np.savez(file, **arrays)

            file.flush()
            os.fsync(file.fileno())

        temporary_path.replace(path)

    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


# ---------------------------------------------------------
# Embedding validation
# ---------------------------------------------------------

def _validate_embedding_matrix(embeddings, expected_rows, dimension):
    """Validate embedding dimensions, numerical stability and normalization."""

    if not isinstance(embeddings, np.ndarray):
        raise TypeError("Embeddings must be a NumPy array.")

    if embeddings.dtype != np.float32:
        raise ValueError("Embeddings must have dtype float32.")

    if embeddings.shape != (expected_rows, dimension):
        raise ValueError(
            f"Expected embedding shape ({expected_rows}, {dimension}), "
            f"got {embeddings.shape}."
        )

    if not np.isfinite(embeddings).all():
        raise ValueError("Embeddings contain NaN or infinite values.")

    if expected_rows:
        norms = np.linalg.norm(embeddings, axis=1)

        if np.any(norms <= 0):
            raise ValueError("Embeddings contain zero-length vectors.")

        if not np.allclose(norms, 1.0, atol=1e-4):
            raise ValueError("Embeddings are not L2-normalized.")


# ---------------------------------------------------------
# Batch processing
# ---------------------------------------------------------

def process_batch(embedder, batch_paths, batch_number):
    """
    Encode one batch.

    A batch-level ImageLoadError triggers individual retries so corrupt
    images can be excluded. Unexpected model and processor errors propagate.
    """

    try:
        embeddings = embedder.encode_images(
            batch_paths,
            batch_size=BATCH_SIZE,
        )

        embeddings = np.asarray(embeddings, dtype=np.float32)

        _validate_embedding_matrix(
            embeddings,
            expected_rows=len(batch_paths),
            dimension=embedder.dim,
        )

        valid_paths = [
            path.relative_to(DATASET_DIR).as_posix()
            for path in batch_paths
        ]

        metadata_records = [
            extract_metadata(path)
            for path in batch_paths
        ]

        return embeddings, valid_paths, metadata_records

    except ImageLoadError:
        print(
            f"\nInvalid image detected in batch {batch_number}. "
            "Retrying images individually."
        )

    embedding_chunks = []
    valid_paths = []
    metadata_records = []

    for path in batch_paths:
        try:
            embedding = embedder.encode_image(path)

        except ImageLoadError as exc:
            print(f"Skipped invalid image {path}: {exc}")
            continue

        # Unexpected model, CUDA and processor failures propagate.
        embedding = np.asarray(embedding, dtype=np.float32)

        _validate_embedding_matrix(
            embedding.reshape(1, -1),
            expected_rows=1,
            dimension=embedder.dim,
        )

        embedding_chunks.append(embedding.reshape(1, -1))

        valid_paths.append(
            path.relative_to(DATASET_DIR).as_posix()
        )

        metadata_records.append(extract_metadata(path))

    if embedding_chunks:
        matrix = np.concatenate(
            embedding_chunks,
            axis=0,
        ).astype(np.float32, copy=False)

    else:
        matrix = np.empty(
            (0, embedder.dim),
            dtype=np.float32,
        )

    _validate_embedding_matrix(
        matrix,
        expected_rows=len(valid_paths),
        dimension=embedder.dim,
    )

    return matrix, valid_paths, metadata_records


# ---------------------------------------------------------
# Checkpoint saving and loading
# ---------------------------------------------------------

def save_checkpoint(batch_number, embeddings, paths, metadata, dimension):
    """Validate and atomically save one completed batch."""

    _validate_embedding_matrix(
        embeddings,
        expected_rows=len(paths),
        dimension=dimension,
    )

    if len(paths) != len(metadata):
        raise ValueError("Checkpoint paths and metadata are misaligned.")

    if len(paths) != len(set(paths)):
        raise ValueError("Checkpoint contains duplicate image paths.")

    for image_path, record in zip(paths, metadata):
        if not isinstance(record, dict):
            raise ValueError("Checkpoint metadata must be dictionaries.")

        if record.get("image_path") != image_path:
            raise ValueError("Checkpoint metadata path mismatch.")

    checkpoint_path = CHECKPOINT_DIR / f"batch_{batch_number:05d}.npz"

    metadata_json = np.asarray(
        [json.dumps(record) for record in metadata],
        dtype=str,
    )

    _atomic_save_npz(
        checkpoint_path,
        embeddings=embeddings,
        paths=np.asarray(paths, dtype=str),
        metadata=metadata_json,
    )


def load_checkpoint(batch_number, expected_paths, dimension):
    """Load and validate an existing checkpoint before resuming."""

    checkpoint_path = CHECKPOINT_DIR / f"batch_{batch_number:05d}.npz"

    if not checkpoint_path.exists():
        raise FileNotFoundError(checkpoint_path)

    try:
        with np.load(checkpoint_path, allow_pickle=False) as data:
            required = {"embeddings", "paths", "metadata"}

            if not required.issubset(data.files):
                raise ValueError("Checkpoint is missing required arrays.")

            embeddings = data["embeddings"]
            paths = data["paths"].tolist()
            metadata_json = data["metadata"].tolist()

    except (OSError, ValueError, KeyError) as exc:
        raise RuntimeError(
            f"Invalid checkpoint: {checkpoint_path}"
        ) from exc

    _validate_embedding_matrix(
        embeddings,
        expected_rows=len(paths),
        dimension=dimension,
    )

    if not all(isinstance(path, str) for path in paths):
        raise ValueError(f"Invalid paths in checkpoint: {checkpoint_path}")

    if len(paths) != len(metadata_json):
        raise ValueError(
            f"Checkpoint alignment error: {checkpoint_path}"
        )

    if len(paths) != len(set(paths)):
        raise ValueError(
            f"Duplicate paths in checkpoint: {checkpoint_path}"
        )

    if not set(paths).issubset(set(expected_paths)):
        raise ValueError(
            "Checkpoint contains paths outside its expected batch: "
            f"{checkpoint_path}"
        )

    metadata = []

    try:
        for image_path, record_json in zip(paths, metadata_json):
            record = json.loads(record_json)

            if not isinstance(record, dict):
                raise ValueError("Metadata record must be an object.")

            if record.get("image_path") != image_path:
                raise ValueError("Checkpoint metadata path mismatch.")

            metadata.append(record)

    except (TypeError, json.JSONDecodeError, ValueError) as exc:
        raise RuntimeError(
            f"Invalid checkpoint metadata: {checkpoint_path}"
        ) from exc

    return embeddings, paths, metadata


# ---------------------------------------------------------
# Checkpoint manifest
# ---------------------------------------------------------

def _build_manifest(dataset_hash, total_images, dimension, model_name):
    return {
        "manifest_version": MANIFEST_VERSION,
        "dataset_hash": dataset_hash,
        "total_images": total_images,
        "batch_size": BATCH_SIZE,
        "embedding_dimension": dimension,
        "model_name": model_name,
    }


def _validate_manifest(manifest_path, expected_manifest):
    if not manifest_path.exists():
        _atomic_write_json(manifest_path, expected_manifest)
        return

    try:
        previous = json.loads(
            manifest_path.read_text(encoding="utf-8")
        )

    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(
            "Checkpoint manifest is unreadable."
        ) from exc

    if previous != expected_manifest:
        raise RuntimeError(
            "Checkpoint manifest does not match the current indexing "
            "configuration or dataset. Use a separate checkpoint directory "
            "for a new indexing run."
        )


# ---------------------------------------------------------
# Final index generation
# ---------------------------------------------------------

def merge_checkpoints(image_batches, dimension):
    """Validate all checkpoints and construct the complete index."""

    all_embeddings = []
    all_paths = []
    all_metadata = []

    for batch_number, expected_paths in enumerate(image_batches):
        embeddings, paths, metadata = load_checkpoint(
            batch_number,
            expected_paths,
            dimension,
        )

        all_embeddings.append(embeddings)
        all_paths.extend(paths)
        all_metadata.extend(metadata)

    if not all_embeddings:
        raise RuntimeError("No checkpoint data found.")

    # Prevent publishing an empty index if all images were invalid.
    if not all_paths:
        raise RuntimeError(
            "Index generation failed: no valid images were embedded."
        )

    matrix = np.concatenate(
        all_embeddings,
        axis=0,
    ).astype(np.float32, copy=False)

    _validate_embedding_matrix(
        matrix,
        expected_rows=len(all_paths),
        dimension=dimension,
    )

    if len(all_paths) != len(set(all_paths)):
        raise RuntimeError(
            "Duplicate image paths found across checkpoints."
        )

    if len(all_paths) != len(all_metadata):
        raise RuntimeError(
            "Final index metadata alignment error."
        )

    # Stage all artifacts before publishing them.
    staged = []

    try:
        for filename, writer in (
            (
                FINAL_ARTIFACTS[0],
                lambda path: _write_npy(path, matrix),
            ),
            (
                FINAL_ARTIFACTS[1],
                lambda path: _write_json(path, all_paths),
            ),
            (
                FINAL_ARTIFACTS[2],
                lambda path: _write_json(path, all_metadata),
            ),
        ):
            final_path = PROCESSED_DIR / filename

            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=PROCESSED_DIR,
                suffix=".tmp",
                delete=False,
            ) as file:
                temporary_path = Path(file.name)

            staged.append((temporary_path, final_path))
            writer(temporary_path)

        # Each replacement is atomic individually.
        for temporary_path, final_path in staged:
            temporary_path.replace(final_path)

    finally:
        for temporary_path, _ in staged:
            if temporary_path.exists():
                temporary_path.unlink()

    print("\nFull index generated.")
    print("Embedding shape:", matrix.shape)
    print("Valid images:", len(all_paths))
    print("Metadata records:", len(all_metadata))


def _write_npy(path, matrix):
    with path.open("wb") as file:
        np.save(file, matrix)
        file.flush()
        os.fsync(file.fileno())


def _write_json(path, value):
    with path.open("w", encoding="utf-8") as file:
        json.dump(value, file, indent=2)
        file.flush()
        os.fsync(file.fileno())


# ---------------------------------------------------------
# Main indexing pipeline
# ---------------------------------------------------------

def build_full_index(overwrite=False):
    """Build a resumable index without accidental artifact replacement."""

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    existing_artifacts = [
        PROCESSED_DIR / filename
        for filename in FINAL_ARTIFACTS
        if (PROCESSED_DIR / filename).exists()
    ]

    if existing_artifacts and not overwrite:
        raise FileExistsError(
            "Final index artifacts already exist. Refusing to overwrite "
            "them. Pass overwrite=True only when replacement is intentional."
        )

    image_paths = discover_images()

    if not image_paths:
        raise RuntimeError("No dataset images found.")

    dataset_hash = get_dataset_hash(image_paths)

    total_batches = (
        len(image_paths) + BATCH_SIZE - 1
    ) // BATCH_SIZE

    image_batches = [
        image_paths[start:start + BATCH_SIZE]
        for start in range(0, len(image_paths), BATCH_SIZE)
    ]

    embedder = CLIPEmbedder()
    dimension = embedder.dim

    manifest_path = CHECKPOINT_DIR / "manifest.json"

    expected_manifest = _build_manifest(
        dataset_hash=dataset_hash,
        total_images=len(image_paths),
        dimension=dimension,
        model_name=embedder.MODEL_NAME,
    )

    _validate_manifest(manifest_path, expected_manifest)

    print("Total images:", len(image_paths))
    print("Total batches:", total_batches)
    print("Embedding dimension:", dimension)

    for batch_number, batch_paths in enumerate(image_batches):
        checkpoint_path = (
            CHECKPOINT_DIR / f"batch_{batch_number:05d}.npz"
        )

        expected_paths = [
            path.relative_to(DATASET_DIR).as_posix()
            for path in batch_paths
        ]

        if checkpoint_path.exists():
            load_checkpoint(
                batch_number,
                expected_paths,
                dimension,
            )

            print(
                f"Validated existing batch "
                f"{batch_number + 1}/{total_batches}"
            )

            continue

        embeddings, paths, metadata = process_batch(
            embedder,
            batch_paths,
            batch_number,
        )

        save_checkpoint(
            batch_number,
            embeddings,
            paths,
            metadata,
            dimension,
        )

        print(
            f"Completed batch {batch_number + 1}/{total_batches} "
            f"| Valid images: {len(paths)}"
        )

    merge_checkpoints(
        [
            [
                path.relative_to(DATASET_DIR).as_posix()
                for path in batch
            ]
            for batch in image_batches
        ],
        dimension,
    )


if __name__ == "__main__":
    build_full_index()
