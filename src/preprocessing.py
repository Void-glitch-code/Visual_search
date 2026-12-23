
import json
import os
import random
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np

from models.embedding import CLIPEmbedder, ImageLoadError
from src.config import DATASET_DIR, PROCESSED_DIR


BATCH_SIZE = 32
MAX_PER_CATEGORY = 125

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def discover_images():
    """Return supported dataset images in deterministic order."""

    if not DATASET_DIR.exists() or not DATASET_DIR.is_dir():
        raise FileNotFoundError(
            f"Dataset directory does not exist: {DATASET_DIR}"
        )

    return sorted(
        path
        for path in DATASET_DIR.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTS
    )


def extract_metadata(image_path):
    """Extract metadata using the dataset directory structure."""

    relative_path = image_path.relative_to(DATASET_DIR)
    parts = relative_path.parts

    if not parts:
        raise ValueError(f"Invalid dataset image path: {image_path}")

    return {
        "image_path": relative_path.as_posix(),
        "category": parts[0],
        "subcategory": parts[1] if len(parts) > 1 else None,
        "brand": parts[2] if len(parts) > 2 else None,
    }


def select_balanced_images(
    max_per_category=MAX_PER_CATEGORY,
    seed=42,
):
    """Select a reproducible, balanced sample from each category."""

    if (
        not isinstance(max_per_category, int)
        or isinstance(max_per_category, bool)
        or max_per_category <= 0
    ):
        raise ValueError(
            "max_per_category must be a positive integer."
        )

    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError("seed must be an integer.")

    categories = defaultdict(list)

    for path in discover_images():
        relative_path = path.relative_to(DATASET_DIR)

        if relative_path.parts:
            categories[relative_path.parts[0]].append(path)

    if not categories:
        raise RuntimeError(
            f"No supported images found in: {DATASET_DIR}"
        )

    rng = random.Random(seed)
    selected = []

    for category in sorted(categories):
        images = categories[category].copy()
        rng.shuffle(images)

        chosen = images[:max_per_category]
        selected.extend(chosen)

        print(
            f"{category}: selected {len(chosen)} "
            f"of {len(images)} images"
        )

    return selected


def _validate_embeddings(embeddings, expected_rows, embedding_dim):
    """Validate shape, dtype and numerical integrity."""

    embeddings = np.asarray(embeddings)

    if embeddings.shape != (expected_rows, embedding_dim):
        raise ValueError(
            f"Expected embedding shape "
            f"({expected_rows}, {embedding_dim}), "
            f"received {embeddings.shape}"
        )

    if not np.issubdtype(embeddings.dtype, np.number):
        raise TypeError("Embeddings must have a numeric dtype.")

    if np.issubdtype(embeddings.dtype, np.complexfloating):
        raise TypeError("Complex embeddings are not supported.")

    embeddings = embeddings.astype(np.float32, copy=False)

    if not np.isfinite(embeddings).all():
        raise ValueError("Embeddings contain non-finite values.")

    norms = np.linalg.norm(embeddings, axis=1)

    if np.any(norms <= 0):
        raise ValueError("Embeddings contain zero-length vectors.")

    if not np.allclose(norms, 1.0, atol=1e-3):
        raise ValueError("Embeddings are not L2-normalised.")

    return embeddings


def _write_artifacts(matrix, valid_paths, metadata_records):
    """Stage and validate artifacts before replacing destination files."""

    if not (
        len(matrix) == len(valid_paths) == len(metadata_records)
    ):
        raise ValueError("Artifact alignment validation failed.")

    if len(set(valid_paths)) != len(valid_paths):
        raise ValueError("Duplicate image paths detected.")

    if [
        record["image_path"] for record in metadata_records
    ] != valid_paths:
        raise ValueError("Metadata paths do not match image paths.")

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    artifacts = {
        "embeddings_500.npy": "npy",
        "image_paths_500.json": "paths",
        "metadata_500.json": "metadata",
    }

    staged_files = {}

    try:
        for filename, artifact_type in artifacts.items():
            destination = PROCESSED_DIR / filename

            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=PROCESSED_DIR,
                prefix=f".{filename}.",
                suffix=".tmp",
                delete=False,
            ) as temporary:
                staged_path = Path(temporary.name)

                # Register immediately so cleanup also handles write failures.
                staged_files[destination] = staged_path

                if artifact_type == "npy":
                    np.save(temporary, matrix)

                elif artifact_type == "paths":
                    temporary.write(
                        json.dumps(
                            valid_paths,
                            indent=2,
                        ).encode("utf-8")
                    )

                else:
                    temporary.write(
                        json.dumps(
                            metadata_records,
                            indent=2,
                        ).encode("utf-8")
                    )

        staged_embeddings = np.load(
            staged_files[PROCESSED_DIR / "embeddings_500.npy"],
            allow_pickle=False,
        )

        staged_paths = json.loads(
            staged_files[PROCESSED_DIR / "image_paths_500.json"]
            .read_text(encoding="utf-8")
        )

        staged_metadata = json.loads(
            staged_files[PROCESSED_DIR / "metadata_500.json"]
            .read_text(encoding="utf-8")
        )

        if staged_embeddings.shape != matrix.shape:
            raise RuntimeError("Staged embedding artifact is invalid.")

        if staged_paths != valid_paths:
            raise RuntimeError("Staged path artifact is invalid.")

        if staged_metadata != metadata_records:
            raise RuntimeError("Staged metadata artifact is invalid.")

        # Each replacement is atomic individually, not as a three-file group.
        for destination, staged_path in staged_files.items():
            os.replace(staged_path, destination)

    finally:
        for staged_path in staged_files.values():
            if staged_path.exists():
                staged_path.unlink()


def build_dataset_index():
    """Build a balanced sample index with image-specific recovery."""

    image_paths = select_balanced_images()

    print(f"\nImages selected: {len(image_paths)}")

    if not image_paths:
        raise RuntimeError("No images selected for indexing.")

    embedder = CLIPEmbedder()
    embedding_dim = embedder.dim

    valid_paths = []
    metadata_records = []
    embedding_chunks = []

    for start in range(0, len(image_paths), BATCH_SIZE):
        batch_paths = image_paths[start:start + BATCH_SIZE]

        try:
            embeddings = embedder.encode_images(
                batch_paths,
                batch_size=BATCH_SIZE,
            )

        except ImageLoadError as batch_error:
            print(
                f"\nImage-loading failure in batch at {start}: "
                f"{batch_error}"
            )
            print("Retrying images individually...")

            for path in batch_paths:
                try:
                    embedding = embedder.encode_image(path)

                except ImageLoadError as image_error:
                    print(f"Skipped {path}: {image_error}")
                    continue

                # Validation errors and model errors must propagate.
                embedding = _validate_embeddings(
                    embedding.reshape(1, -1),
                    expected_rows=1,
                    embedding_dim=embedding_dim,
                )

                embedding_chunks.append(embedding)
                valid_paths.append(
                    path.relative_to(DATASET_DIR).as_posix()
                )
                metadata_records.append(extract_metadata(path))

        else:
            # Never treat invalid model output as a corrupt image.
            embeddings = _validate_embeddings(
                embeddings,
                expected_rows=len(batch_paths),
                embedding_dim=embedding_dim,
            )

            embedding_chunks.append(embeddings)

            valid_paths.extend(
                path.relative_to(DATASET_DIR).as_posix()
                for path in batch_paths
            )

            metadata_records.extend(
                extract_metadata(path)
                for path in batch_paths
            )

        completed = min(
            start + BATCH_SIZE,
            len(image_paths),
        )

        print(
            f"Processed {completed}/{len(image_paths)} "
            f"| Valid: {len(valid_paths)}"
        )

    if not embedding_chunks:
        raise RuntimeError(
            "No valid image embeddings were generated."
        )

    matrix = np.concatenate(
        embedding_chunks,
        axis=0,
    ).astype(np.float32, copy=False)

    matrix = _validate_embeddings(
        matrix,
        expected_rows=len(valid_paths),
        embedding_dim=embedding_dim,
    )

    _write_artifacts(
        matrix,
        valid_paths,
        metadata_records,
    )

    print("\nIndex generation complete.")
    print("Embedding shape:", matrix.shape)
    print("Valid images:", len(valid_paths))
    print("Metadata records:", len(metadata_records))
    print("Embedding dtype:", matrix.dtype)


if __name__ == "__main__":
    build_dataset_index()
