
import redis.asyncio as redis
from redis.asyncio import Redis

from database.config import get_redis_config

redis_client: Redis | None = None


async def connect_redis() -> None:
    global redis_client

    config = get_redis_config()

    client = redis.Redis.from_url(
        config["url"],
        encoding="utf-8",
        decode_responses=True,
        socket_connect_timeout=config["socket_connect_timeout"],
        socket_timeout=config["socket_timeout"],
        health_check_interval=config["health_check_interval"],
    )

    try:
        await client.ping()
        redis_client = client
    except Exception:
        await client.aclose()
        redis_client = None
        raise


async def close_redis() -> None:
    global redis_client

    if redis_client is not None:
        await redis_client.aclose()
        redis_client = None


def get_redis() -> Redis:
    if redis_client is None:
        raise RuntimeError("Redis is not initialised.")

    return redis_client
