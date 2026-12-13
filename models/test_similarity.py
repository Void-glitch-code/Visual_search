
import numpy as np

from models.similarity import list_images, extract_metadata, search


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
