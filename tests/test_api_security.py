
from fastapi.testclient import TestClient

from main import app, DATASET_ROOT


client = TestClient(app)


def test_valid_dataset_image():
    image_path = (
        "Shoes/Sneakers and Athletic Shoes/"
        "Patagonia/7892188.328497.jpg"
    )

    response = client.get(
        f"/api/v1/images/{image_path}"
    )

    assert response.status_code == 200
    assert response.headers["content-type"] == "image/jpeg"


def test_forward_slash_traversal():
    response = client.get(
        "/api/v1/images/../../../main.py"
    )

    assert response.status_code in (400, 404)


def test_backslash_traversal():
    response = client.get(
        "/api/v1/images/..%5C..%5C..%5Cmain.py"
    )

    assert response.status_code in (400, 404)


def test_nonexistent_image():
    response = client.get(
        "/api/v1/images/nonexistent/test.jpg"
    )

    assert response.status_code == 404


def test_unsupported_extension():
    response = client.get(
        "/api/v1/images/test.exe"
    )

    assert response.status_code == 400
