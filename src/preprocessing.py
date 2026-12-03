
import json
from pathlib import Path
import random
from collections import defaultdict

import numpy as np
from PIL import UnidentifiedImageError

from ML.embedding import CLIPEmbedder


ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT / "data" / "dataset" / "dataset"
PROCESSED_DIR = ROOT / "data" / "processed"

BATCH_SIZE = 32
MAX_IMAGES = 500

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


def build_dataset_index():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    image_paths = select_balanced_images()

    print(f"Images selected: {len(image_paths)}")

    embedder = CLIPEmbedder()

    valid_paths = []
    metadata_records = []
    embedding_chunks = []

    for start in range(0, len(image_paths), BATCH_SIZE):
        batch_paths = image_paths[start:start + BATCH_SIZE]

        try:
            embeddings = embedder.encode_images(
                batch_paths,
                batch_size=BATCH_SIZE
            )

            embedding_chunks.append(embeddings)

            for path in batch_paths:
                valid_paths.append(path.relative_to(DATASET_DIR).as_posix())
                metadata_records.append(extract_metadata(path))

        except Exception as batch_error:
            print(f"Batch failed at {start}: {batch_error}")

            # Retry images individually so one corrupt file
            # does not discard the entire batch.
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

        completed = min(start + BATCH_SIZE, len(image_paths))
        print(f"Processed {completed}/{len(image_paths)}")

    if not embedding_chunks:
        raise RuntimeError("No valid image embeddings were generated.")

    matrix = np.concatenate(embedding_chunks).astype(np.float32)

    np.save(PROCESSED_DIR / "embeddings_500.npy", matrix)

    (PROCESSED_DIR / "image_paths_500.json").write_text(
        json.dumps(valid_paths, indent=2)
    )

    (PROCESSED_DIR / "metadata_500.json").write_text(
        json.dumps(metadata_records, indent=2)
    )
    

    print("\nIndex generation complete.")
    print("Embedding shape:", matrix.shape)
    print("Valid images:", len(valid_paths))
    print("Metadata records:", len(metadata_records))
    print("Embedding dtype:", matrix.dtype)


def select_balanced_images(max_per_category=125, seed=42):
    categories = defaultdict(list)

    for path in discover_images():
        category = path.relative_to(DATASET_DIR).parts[0]
        categories[category].append(path)

    rng = random.Random(seed)
    selected = []

    for category in sorted(categories):
        images = categories[category]
        rng.shuffle(images)

        chosen = images[:max_per_category]
        selected.extend(chosen)

        print(f"{category}: selected {len(chosen)} images")

    return selected


if __name__ == "__main__":
    build_dataset_index()
