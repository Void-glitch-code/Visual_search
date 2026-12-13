
import numpy as np
from PIL import Image

from models.embedding import CLIPEmbedder


def test_batch_embedding_shape(tmp_path):
    embedder = CLIPEmbedder()

    image_paths = []

    for i in range(3):
        image = Image.new(
            "RGB",
            (224, 224),
            color=(i * 50, 100, 150)
        )

        path = tmp_path / f"image_{i}.jpg"
        image.save(path)
        image_paths.append(path)

    embeddings = embedder.encode_images(
        image_paths,
        batch_size=2
    )

    assert embeddings.shape == (3, 512)
    assert embeddings.dtype == np.float32


def test_embedding_normalization(tmp_path):
    embedder = CLIPEmbedder()

    image = Image.new("RGB", (224, 224), color="red")
    path = tmp_path / "test.jpg"
    image.save(path)

    embedding = embedder.encode_image(path)

    assert np.isclose(np.linalg.norm(embedding), 1.0, atol=1e-5)


def test_empty_batch():
    embedder = CLIPEmbedder()

    embeddings = embedder.encode_images([])

    assert embeddings.shape == (0, 512)


def test_invalid_batch_size():
    embedder = CLIPEmbedder()

    try:
        embedder.encode_images([], batch_size=0)
        assert False, "Expected ValueError"
    except ValueError:
        pass
