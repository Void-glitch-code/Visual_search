
import logging

import pytest
from fastapi.testclient import TestClient

import main


client = TestClient(main.app)


@pytest.fixture
def capture_api_logs(caplog):
    caplog.set_level(logging.INFO, logger="visual_search")
    return caplog


def test_unmatched_url_path_is_not_logged(capture_api_logs):
    marker = "PRIVATE_PATH_SENTINEL"

    response = client.get(f"/{marker}")

    assert response.status_code == 404
    assert marker not in capture_api_logs.text
    assert "<unmatched>" in capture_api_logs.text


def test_dataset_filename_is_not_logged(capture_api_logs):
    marker = "PRIVATE_FILENAME_SENTINEL.jpg"

    response = client.get(
        f"/api/v1/images/{marker}"
    )

    assert response.status_code == 404
    assert marker not in capture_api_logs.text
    assert "/api/v1/images/{image_path:path}" in (
        capture_api_logs.text
    )


def test_uploaded_filename_is_not_logged(
    capture_api_logs,
    monkeypatch,
):
    async def bypass_rate_limit(**kwargs):
        return None

    monkeypatch.setattr(
        main,
        "enforce_leaky_bucket",
        bypass_rate_limit,
    )

    marker = "PRIVATE_UPLOAD_FILENAME_SENTINEL.png"

    response = client.post(
        "/api/v1/embed",
        files={
            "file": (
                marker,
                b"invalid image data",
                "image/png",
            )
        },
    )

    assert response.status_code == 400
    assert marker not in capture_api_logs.text
    assert "/api/v1/embed" in capture_api_logs.text
