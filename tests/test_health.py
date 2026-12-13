import json

import pytest
from redis.exceptions import RedisError

import main


class FakeRedis:
    async def ping(self):
        return True


class FakeEmbedder:
    device = "cpu"


@pytest.mark.asyncio
async def test_health_returns_200_when_all_services_are_available(
    monkeypatch,
):
    monkeypatch.setattr(
        main.app.state,
        "embedder",
        FakeEmbedder(),
        raising=False,
    )
    monkeypatch.setattr(
        main,
        "get_redis",
        lambda: FakeRedis(),
    )

    response = await main.health_check()
    body = json.loads(response.body)

    assert response.status_code == 200
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["redis_available"] is True
    assert body["device"] == "cpu"


@pytest.mark.asyncio
async def test_health_returns_503_when_redis_is_unavailable(
    monkeypatch,
):
    class UnavailableRedis:
        async def ping(self):
            raise RedisError("Simulated Redis failure")

    monkeypatch.setattr(
        main.app.state,
        "embedder",
        FakeEmbedder(),
        raising=False,
    )
    monkeypatch.setattr(
        main,
        "get_redis",
        lambda: UnavailableRedis(),
    )

    response = await main.health_check()
    body = json.loads(response.body)

    assert response.status_code == 503
    assert body["status"] == "degraded"
    assert body["model_loaded"] is True
    assert body["redis_available"] is False


@pytest.mark.asyncio
async def test_health_returns_503_when_model_is_not_loaded(
    monkeypatch,
):
    monkeypatch.setattr(
        main.app.state,
        "embedder",
        None,
        raising=False,
    )
    monkeypatch.setattr(
        main,
        "get_redis",
        lambda: FakeRedis(),
    )

    response = await main.health_check()
    body = json.loads(response.body)

    assert response.status_code == 503
    assert body["status"] == "starting"
    assert body["model_loaded"] is False
    assert body["redis_available"] is True
    assert body["device"] is None