
from io import BytesIO

import pytest

from fastapi import HTTPException
from fastapi.testclient import TestClient
from PIL import Image
from starlette.datastructures import Headers, UploadFile

import main


client = TestClient(main.app)


# --------------------------------------------------
# Test helpers
# --------------------------------------------------

def create_image_bytes(
    image_format="PNG",
    size=(32, 32),
    mode="RGB",
):
    color = "orange" if mode == "RGB" else 1
    image = Image.new(mode, size, color=color)

    buffer = BytesIO()
    image.save(buffer, format=image_format)

    return buffer.getvalue()


def create_upload(
    contents,
    filename="test.png",
    content_type="image/png",
):
    return UploadFile(
        filename=filename,
        file=BytesIO(contents),
        headers=Headers({
            "content-type": content_type
        }),
    )


async def bypass_rate_limit(**kwargs):
    return None


def fail_if_inference_called():
    raise AssertionError(
        "CLIP inference must not run for invalid uploads."
    )


# --------------------------------------------------
# Direct image validation tests
# --------------------------------------------------

def test_accepts_valid_image():
    contents = create_image_bytes("PNG")

    image = main.validate_image(
        contents,
        "image/png",
    )

    assert image.mode == "RGB"
    assert image.size == (32, 32)


def test_rejects_mismatched_mime_type():
    contents = create_image_bytes("PNG")

    with pytest.raises(HTTPException) as exc_info:
        main.validate_image(contents, "image/jpeg")

    assert exc_info.value.status_code == 400
    assert exc_info.value.detail == (
        "Declared file type does not match actual image format."
    )


def test_rejects_corrupted_image():
    contents = b"This is not a valid image."

    with pytest.raises(HTTPException) as exc_info:
        main.validate_image(contents, "image/png")

    assert exc_info.value.status_code == 400
    assert exc_info.value.detail == "Invalid or corrupted image."


@pytest.mark.asyncio
async def test_rejects_unsupported_mime_type():
    upload = create_upload(
        create_image_bytes("PNG"),
        content_type="image/gif",
    )

    with pytest.raises(HTTPException) as exc_info:
        await main.read_and_validate_upload(upload)

    assert exc_info.value.status_code == 400


@pytest.mark.asyncio
async def test_rejects_upload_larger_than_maximum_size():
    contents = b"x" * (main.MAX_UPLOAD_SIZE + 1)
    upload = create_upload(contents)

    with pytest.raises(HTTPException) as exc_info:
        await main.read_and_validate_upload(upload)

    assert exc_info.value.status_code == 413
    assert exc_info.value.detail == (
        "Image size must not exceed 10 MB."
    )


def test_rejects_image_exceeding_pixel_limit():
    contents = create_image_bytes(
        "PNG",
        size=(5000, 4001),
        mode="1",
    )

    with pytest.raises(HTTPException) as exc_info:
        main.validate_image(contents, "image/png")

    assert exc_info.value.status_code == 413
    assert exc_info.value.detail == (
        "Image dimensions are too large."
    )


def test_rejects_pillow_decompression_bomb(monkeypatch):
    def simulate_decompression_bomb(*args, **kwargs):
        raise Image.DecompressionBombError(
            "Simulated decompression bomb"
        )

    monkeypatch.setattr(
        main.Image,
        "open",
        simulate_decompression_bomb,
    )

    with pytest.raises(HTTPException) as exc_info:
        main.validate_image(
            b"fake image data",
            "image/png",
        )

    assert exc_info.value.status_code == 413
    assert exc_info.value.detail == (
        "Image dimensions are too large."
    )


# --------------------------------------------------
# API endpoint security tests
# --------------------------------------------------

@pytest.mark.parametrize(
    "endpoint",
    [
        "/api/v1/embed",
        "/api/v1/search",
    ],
)
def test_endpoints_reject_corrupted_images_before_inference(
    endpoint,
    monkeypatch,
):
    monkeypatch.setattr(
        main,
        "enforce_leaky_bucket",
        bypass_rate_limit,
    )

    monkeypatch.setattr(
        main,
        "get_embedder",
        fail_if_inference_called,
    )

    response = client.post(
        endpoint,
        files={
            "file": (
                "corrupted.png",
                b"not a valid image",
                "image/png",
            )
        },
    )

    assert response.status_code == 400
    assert response.json()["detail"] == (
        "Invalid or corrupted image."
    )


def test_embed_endpoint_rejects_oversized_upload_before_inference(
    monkeypatch,
):
    monkeypatch.setattr(
        main,
        "enforce_leaky_bucket",
        bypass_rate_limit,
    )

    monkeypatch.setattr(
        main,
        "get_embedder",
        fail_if_inference_called,
    )

    oversized_contents = (
        b"x" * (main.MAX_UPLOAD_SIZE + 1)
    )

    response = client.post(
        "/api/v1/embed",
        files={
            "file": (
                "large.jpg",
                oversized_contents,
                "image/jpeg",
            )
        },
    )

    assert response.status_code == 413
    assert response.json()["detail"] == (
        "Image size must not exceed 10 MB."
    )


# --------------------------------------------------
# Request schema validation
# --------------------------------------------------

@pytest.mark.parametrize(
    "endpoint",
    [
        "/api/v1/embed",
        "/api/v1/search",
    ],
)
def test_rejects_missing_upload(endpoint):
    response = client.post(endpoint)

    assert response.status_code == 422


def test_search_rejects_invalid_top_k():
    valid_image = create_image_bytes("PNG")

    response = client.post(
        "/api/v1/search?top_k=0",
        files={
            "file": (
                "test.png",
                valid_image,
                "image/png",
            )
        },
    )

    assert response.status_code == 422
