
import numpy as np
import pytest
from fastapi.testclient import TestClient

import database.retrieval as retrieval
import main


def test_retrieval_uses_parameterized_query(monkeypatch):
    executions = []

    class FakeCursor:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def execute(self, query, params=None):
            executions.append((query, params))

        def fetchall(self):
            return []

    class FakeConnection:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def cursor(self):
            return FakeCursor()

    monkeypatch.setattr(
        retrieval,
        "get_connection",
        lambda: FakeConnection(),
    )

    monkeypatch.setattr(
        retrieval,
        "register_vector",
        lambda conn: None,
    )

    result = retrieval.search_similar_images(
        np.zeros(512, dtype=np.float32),
        top_k=7,
    )

    query, params = executions[-1]

    assert result == []
    assert "%s" in query
    assert isinstance(params, tuple)
    assert len(params) == 3
    assert params[2] == 7


def test_retrieval_rejects_invalid_top_k_before_database_access(
    monkeypatch,
):
    def fail_database_access():
        pytest.fail("Database should not be accessed.")

    monkeypatch.setattr(
        retrieval,
        "get_connection",
        fail_database_access,
    )

    with pytest.raises(ValueError):
        retrieval.search_similar_images(
            np.zeros(512, dtype=np.float32),
            top_k=51,
        )


def test_api_rejects_sql_injection_in_top_k():
    from io import BytesIO
    from PIL import Image

    buffer = BytesIO()
    Image.new("RGB", (32, 32)).save(buffer, format="PNG")

    client = TestClient(main.app)

    response = client.post(
        "/api/v1/search",
        params={
            "top_k": "1; DROP TABLE image_embeddings"
        },
        files={
            "file": (
                "test.png",
                buffer.getvalue(),
                "image/png",
            )
        },
    )

    assert response.status_code == 422
