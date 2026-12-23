import tempfile
from pathlib import Path

import numpy as np
import src.preprocessing as preprocessing


def main():
    original_dir = preprocessing.PROCESSED_DIR

    with tempfile.TemporaryDirectory() as temp:
        preprocessing.PROCESSED_DIR = Path(temp)

        try:
            matrix = np.random.default_rng(42).random(
                (4, 512), dtype=np.float32
            )

            matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)

            paths = [
                f"Boots/test_{i}.jpg"
                for i in range(4)
            ]

            metadata = [
                {
                    "image_path": path,
                    "category": "Boots",
                    "subcategory": "Test",
                    "brand": "TestBrand",
                }
                for path in paths
            ]

            preprocessing._write_artifacts(
                matrix, paths, metadata
            )

            embeddings = np.load(
                Path(temp) / "embeddings_500.npy",
                allow_pickle=False,
            )

            import json

            saved_paths = json.loads(
                (Path(temp) / "image_paths_500.json").read_text()
            )

            saved_metadata = json.loads(
                (Path(temp) / "metadata_500.json").read_text()
            )

            assert embeddings.shape == (4, 512)
            assert np.allclose(embeddings, matrix)
            assert saved_paths == paths
            assert saved_metadata == metadata

            print("Embedding artifact: PASSED")
            print("Path artifact: PASSED")
            print("Metadata artifact: PASSED")
            print("Alignment: PASSED")

        finally:
            preprocessing.PROCESSED_DIR = original_dir


if __name__ == "__main__":
    main()
