
import hashlib
import json
from pathlib import Path

import numpy as np

from ML.embedding import CLIPEmbedder


ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT / "data" / "dataset" / "dataset"
PROCESSED_DIR = ROOT / "data" / "processed"
CHECKPOINT_DIR = PROCESSED_DIR / "checkpoints"

BATCH_SIZE = 32
EMBEDDING_DIM = 512

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def discover_images():
    return sorted(
        path for path in DATASET_DIR.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTS
    )


def extract_metadata(image_path):
    relative_path = image_path.relative_to(DATASET_DIR)
    parts = relative_path.parts

    return {
        "image_path": relative_path.as_posix(),
        "category": parts[0] if len(parts) > 0 else None,
        "subcategory": parts[1] if len(parts) > 1 else None,
        "brand": parts[2] if len(parts) > 2 else None,
    }


def get_dataset_hash(paths):
    content = "\n".join(
        path.relative_to(DATASET_DIR).as_posix()
        for path in paths
    )
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def save_checkpoint(batch_number, embeddings, paths, metadata):
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    checkpoint_path = CHECKPOINT_DIR / f"batch_{batch_number:05d}.npz"
    temporary_path = CHECKPOINT_DIR / f"batch_{batch_number:05d}.tmp"

    metadata_json = [
        json.dumps(record) for record in metadata
    ]

    # Write atomically so incomplete checkpoints are not mistaken
    # for completed batches.
    with temporary_path.open("wb") as file:
        np.savez(
            file,
            embeddings=np.asarray(embeddings, dtype=np.float32),
            paths=np.asarray(paths, dtype=str),
            metadata=np.asarray(metadata_json, dtype=str),
        )

    temporary_path.replace(checkpoint_path)


def process_batch(embedder, batch_paths, batch_number):
    valid_paths = []
    metadata_records = []
    embedding_chunks = []

    try:
        embeddings = embedder.encode_images(
            batch_paths,
            batch_size=BATCH_SIZE
        )

        valid_paths = [
            path.relative_to(DATASET_DIR).as_posix()
            for path in batch_paths
        ]
        metadata_records = [
            extract_metadata(path) for path in batch_paths
        ]
        embedding_chunks.append(embeddings)

    except Exception as batch_error:
        print(f"\nBatch {batch_number} failed: {batch_error}")
        print("Retrying images individually...")

        for path in batch_paths:
            try:
                embedding = embedder.encode_image(path)

                embedding_chunks.append(embedding.reshape(1, -1))
                valid_paths.append(
                    path.relative_to(DATASET_DIR).as_posix()
                )
                metadata_records.append(extract_metadata(path))

            except Exception as image_error:
                print(f"Skipped {path}: {image_error}")

    if embedding_chunks:
        matrix = np.concatenate(embedding_chunks).astype(np.float32)
    else:
        matrix = np.empty((0, EMBEDDING_DIM), dtype=np.float32)

    return matrix, valid_paths, metadata_records


def merge_checkpoints(total_batches):
    all_embeddings = []
    all_paths = []
    all_metadata = []

    for batch_number in range(total_batches):
        checkpoint_path = (
            CHECKPOINT_DIR / f"batch_{batch_number:05d}.npz"
        )

        with np.load(checkpoint_path, allow_pickle=False) as data:
            embeddings = data["embeddings"]
            paths = data["paths"].tolist()
            metadata_json = data["metadata"].tolist()

        if embeddings.ndim != 2 or embeddings.shape[1] != EMBEDDING_DIM:
            raise ValueError(f"Invalid embedding shape in {checkpoint_path}")

        if not (len(embeddings) == len(paths) == len(metadata_json)):
            raise ValueError(f"Checkpoint alignment error: {checkpoint_path}")

        all_embeddings.append(embeddings)
        all_paths.extend(paths)
        all_metadata.extend(json.loads(item) for item in metadata_json)

    if not all_embeddings:
        raise RuntimeError("No checkpoint data found.")

    matrix = np.concatenate(all_embeddings).astype(np.float32)

    np.save(PROCESSED_DIR / "embeddings_full.npy", matrix)

    (PROCESSED_DIR / "image_paths_full.json").write_text(
        json.dumps(all_paths, indent=2)
    )

    (PROCESSED_DIR / "metadata_full.json").write_text(
        json.dumps(all_metadata, indent=2)
    )

    print("\nFull index generated.")
    print("Embedding shape:", matrix.shape)
    print("Valid images:", len(all_paths))
    print("Metadata records:", len(all_metadata))


def build_full_index():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    image_paths = discover_images()

    if not image_paths:
        raise RuntimeError("No dataset images found.")

    dataset_hash = get_dataset_hash(image_paths)
    manifest_path = CHECKPOINT_DIR / "manifest.json"

    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text())

        if previous["dataset_hash"] != dataset_hash:
            raise RuntimeError(
                "Dataset has changed since the checkpoints were created. "
                "Use a new checkpoint directory or clear the old one."
            )
    else:
        manifest_path.write_text(json.dumps({
            "dataset_hash": dataset_hash,
            "total_images": len(image_paths),
            "batch_size": BATCH_SIZE,
        }, indent=2))

    total_batches = (
        len(image_paths) + BATCH_SIZE - 1
    ) // BATCH_SIZE

    print("Total images:", len(image_paths))
    print("Total batches:", total_batches)

    embedder = CLIPEmbedder()

    for batch_number, start in enumerate(
        range(0, len(image_paths), BATCH_SIZE)
    ):
        checkpoint_path = (
            CHECKPOINT_DIR / f"batch_{batch_number:05d}.npz"
        )

        if checkpoint_path.exists():
            print(
                f"Skipping completed batch "
                f"{batch_number + 1}/{total_batches}"
            )
            continue

        batch_paths = image_paths[start:start + BATCH_SIZE]

        embeddings, paths, metadata = process_batch(
            embedder,
            batch_paths,
            batch_number
        )

        save_checkpoint(
            batch_number,
            embeddings,
            paths,
            metadata
        )

        print(
            f"Completed batch {batch_number + 1}/{total_batches} "
            f"| Valid images: {len(paths)}"
        )

    merge_checkpoints(total_batches)


if __name__ == "__main__":
    build_full_index()
