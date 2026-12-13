
from io import BytesIO

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

import main


def test_database_exception_does_not_leak_to_client(monkeypatch):

    async def bypass_rate_limit(**kwargs):
        return None

    class FakeEmbedder:
        def encode_image(self, image):
            return np.zeros(512, dtype=np.float32)

    def simulated_database_failure(*args, **kwargs):
        raise RuntimeError(
            "DB_INTERNAL_SENTINEL: internal database failure"
        )

    monkeypatch.setattr(
        main,
        "enforce_leaky_bucket",
        bypass_rate_limit,
    )

    monkeypatch.setattr(
        main,
        "get_embedder",
        lambda: FakeEmbedder(),
    )

    monkeypatch.setattr(
        main,
        "search_similar_images",
        simulated_database_failure,
    )

    buffer = BytesIO()
    Image.new("RGB", (32, 32)).save(buffer, format="PNG")

    client = TestClient(
        main.app,
        raise_server_exceptions=False,
    )

    response = client.post(
        "/api/v1/search",
        files={
            "file": (
                "query.png",
                buffer.getvalue(),
                "image/png",
            )
        },
    )

    assert response.status_code == 500

    assert "DB_INTERNAL_SENTINEL" not in response.text
    assert "Traceback" not in response.text
    assert "internal database failure" not in response.text
