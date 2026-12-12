
import pytest_asyncio

from database.redis_client import connect_redis, close_redis


@pytest_asyncio.fixture
async def redis_connection():
    await connect_redis()
    try:
        yield
    finally:
        await close_redis()
