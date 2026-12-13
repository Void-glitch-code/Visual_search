import pytest

import main


@pytest.mark.asyncio
async def test_lifespan_closes_redis_on_shutdown(monkeypatch):
    events = []

    async def fake_connect_redis():
        events.append("redis_connected")

    async def fake_close_redis():
        events.append("redis_closed")

    class FakeEmbedder:
        device = "cpu"

    monkeypatch.setattr(main, "connect_redis", fake_connect_redis)
    monkeypatch.setattr(main, "close_redis", fake_close_redis)
    monkeypatch.setattr(main, "CLIPEmbedder", FakeEmbedder)

    async with main.lifespan(main.app):
        assert main.app.state.embedder is not None
        assert events == ["redis_connected"]

    assert main.app.state.embedder is None
    assert events == ["redis_connected", "redis_closed"]


@pytest.mark.asyncio
async def test_lifespan_closes_redis_when_clip_initialization_fails(
    monkeypatch,
):
    events = []

    async def fake_connect_redis():
        events.append("redis_connected")

    async def fake_close_redis():
        events.append("redis_closed")

    class FailingEmbedder:
        def __init__(self):
            raise RuntimeError("Simulated CLIP initialization failure")

    monkeypatch.setattr(main, "connect_redis", fake_connect_redis)
    monkeypatch.setattr(main, "close_redis", fake_close_redis)
    monkeypatch.setattr(main, "CLIPEmbedder", FailingEmbedder)

    with pytest.raises(
        RuntimeError,
        match="Simulated CLIP initialization failure",
    ):
        async with main.lifespan(main.app):
            pytest.fail("Application should not finish startup.")

    assert main.app.state.embedder is None
    assert events == ["redis_connected", "redis_closed"]