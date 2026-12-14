
import numpy as np
import pytest

from models.similarity import list_images, extract_metadata, search, build_index


def test_list_images(tmp_path):
    # Arrange: create a temporary dataset
    (tmp_path / "Boots" / "Ankle" / "adidas").mkdir(parents=True)
    (tmp_path / "Shoes").mkdir()

    (tmp_path / "Boots" / "Ankle" / "adidas" / "boot.jpg").touch()
    (tmp_path / "Shoes" / "shoe.png").touch()
    (tmp_path / "Shoes" / "notes.txt").touch()

    # Act
    images = list_images(tmp_path)

    # Assert
    assert len(images) == 2
    assert "Boots/Ankle/adidas/boot.jpg" in images
    assert "Shoes/shoe.png" in images


def test_extract_metadata(tmp_path):
    image = (
        tmp_path / "Boots" / "Ankle" / "adidas" / "boot.jpg"
    )
    image.parent.mkdir(parents=True)
    image.touch()

    metadata = extract_metadata(image, tmp_path)

    assert metadata["image_path"] == "Boots/Ankle/adidas/boot.jpg"
    assert metadata["category"] == "Boots"
    assert metadata["subcategory"] == "Ankle"
    assert metadata["brand"] == "adidas"


def test_search_returns_top_k():
    matrix = np.array([
        [1.0, 0.0],
        [0.0, 1.0],
        [0.707, 0.707]
    ], dtype=np.float32)

    query = np.array([1.0, 0.0], dtype=np.float32)

    results = search(query, matrix, k=2)

    assert len(results) == 2
    assert results[0][0] == 0
    assert results[1][0] == 2
    assert results[0][1] > results[1][1]


def test_search_excludes_query_image():
    matrix = np.array([
        [1.0, 0.0],
        [0.0, 1.0],
        [0.707, 0.707]
    ], dtype=np.float32)

    query = np.array([1.0, 0.0], dtype=np.float32)

    results = search(query, matrix, k=2, exclude=0)

    assert len(results) == 2
    assert all(index != 0 for index, score in results)

def test_search_rejects_invalid_k():
    matrix = np.array([[1, 0]], dtype=np.float32)
    query = np.array([1, 0], dtype=np.float32)

    for k in [0, -1, 1.5, True]:
        with pytest.raises(ValueError):
            search(query, matrix, k=k)


def test_search_rejects_dimension_mismatch():
    matrix = np.array([[1, 0]], dtype=np.float32)
    query = np.array([1, 0, 1], dtype=np.float32)

    with pytest.raises(ValueError):
        search(query, matrix)


def test_search_rejects_empty_matrix():
    matrix = np.empty((0, 512), dtype=np.float32)
    query = np.ones(512, dtype=np.float32)

    with pytest.raises(ValueError):
        search(query, matrix)


def test_search_rejects_invalid_exclude_index():
    matrix = np.array([[1, 0], [0, 1]], dtype=np.float32)
    query = np.array([1, 0], dtype=np.float32)

    with pytest.raises(ValueError):
        search(query, matrix, exclude=5)


def test_search_does_not_mutate_matrix():
    matrix = np.array([[1, 0], [0, 1]], dtype=np.float32)
    original = matrix.copy()
    query = np.array([1, 0], dtype=np.float32)

    search(query, matrix, exclude=0)

    np.testing.assert_array_equal(matrix, original)    

def test_build_index_rejects_empty_directory(tmp_path):
    class DummyEmbedder:
        def encode_image(self, image):
            raise AssertionError("Should not be called")

    with pytest.raises(ValueError, match="No supported images found"):
        build_index(DummyEmbedder(), tmp_path)


def test_build_index_rejects_all_invalid_images(tmp_path):
    (tmp_path / "invalid.jpg").write_bytes(b"not an image")

    class DummyEmbedder:
        def encode_image(self, image):
            raise ValueError("Invalid image")

    with pytest.raises(ValueError, match="No valid image embeddings"):
        build_index(DummyEmbedder(), tmp_path)