import json
import tempfile
from pathlib import Path

import numpy as np
import src.preprocessing as preprocessing
from models.embedding import ImageLoadError


class FakeEmbedder:
    dim = 512

    def encode_images(self, images, batch_size=32):
        if any(path.name == "corrupt.jpg" for path in images):
            raise ImageLoadError("Simulated corrupt image")

        return self._vectors(len(images))

    def encode_image(self, image):
        if image.name == "corrupt.jpg":
            raise ImageLoadError("Simulated corrupt image")

        return self._vectors(1)[0]

    @staticmethod
    def _vectors(count):
        rng = np.random.default_rng(42)
        vectors = rng.random((count, 512), dtype=np.float32)
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def main():
    original_dataset = preprocessing.DATASET_DIR
    original_processed = preprocessing.PROCESSED_DIR
    original_selector = preprocessing.select_balanced_images
    original_embedder = preprocessing.CLIPEmbedder

    try:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            dataset = root / "dataset"
            output = root / "processed"

            category = dataset / "Boots" / "Test"
            category.mkdir(parents=True)

            paths = [
                category / "good_1.jpg",
                category / "corrupt.jpg",
                category / "good_2.jpg",
            ]

            for path in paths:
                path.touch()

            preprocessing.DATASET_DIR = dataset
            preprocessing.PROCESSED_DIR = output
            preprocessing.select_balanced_images = lambda: paths
            preprocessing.CLIPEmbedder = FakeEmbedder

            preprocessing.build_dataset_index()

            embeddings = np.load(
                output / "embeddings_500.npy",
                allow_pickle=False,
            )

            saved_paths = json.loads(
                (output / "image_paths_500.json").read_text()
            )

            metadata = json.loads(
                (output / "metadata_500.json").read_text()
            )

            assert embeddings.shape == (2, 512)
            assert len(saved_paths) == 2
            assert len(metadata) == 2
            assert all("corrupt.jpg" not in path for path in saved_paths)
            assert [item["image_path"] for item in metadata] == saved_paths

            print("Valid images retained: PASSED")
            print("Corrupt image skipped: PASSED")
            print("Embedding/path alignment: PASSED")
            print("Metadata alignment: PASSED")

    finally:
        preprocessing.DATASET_DIR = original_dataset
        preprocessing.PROCESSED_DIR = original_processed
        preprocessing.select_balanced_images = original_selector
        preprocessing.CLIPEmbedder = original_embedder


if __name__ == "__main__":
    main()
