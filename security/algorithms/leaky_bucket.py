
import logging
import math
import time

from fastapi import HTTPException, status
from redis.exceptions import RedisError

from database.redis_client import get_redis


# --------------------------------------------------
# Logging configuration
# --------------------------------------------------

logger = logging.getLogger("visual_search.rate_limiter")


# --------------------------------------------------
# Leaky Bucket Lua script
# --------------------------------------------------

LEAKY_BUCKET_SCRIPT = """
local capacity = tonumber(ARGV[1])
local leak_interval_ms = tonumber(ARGV[2])

-- Use Redis server time to avoid worker clock differences.
local redis_time = redis.call("TIME")
local now = (tonumber(redis_time[1]) * 1000)
           + math.floor(tonumber(redis_time[2]) / 1000)

local level = tonumber(redis.call("HGET", KEYS[1], "level")) or 0
local last_time = tonumber(redis.call("HGET", KEYS[1], "last_time")) or now

-- Calculate how much water has leaked since the last request.
local elapsed = math.max(0, now - last_time)
level = math.max(0, level - (elapsed / leak_interval_ms))

local allowed = 0
local retry_after_ms = 0

if level + 1 <= capacity then
    level = level + 1
    allowed = 1
else
    retry_after_ms = math.ceil(
        (level + 1 - capacity) * leak_interval_ms
    )
end

redis.call(
    "HSET",
    KEYS[1],
    "level", level,
    "last_time", now
)

-- Remove inactive buckets automatically.
redis.call("PEXPIRE", KEYS[1], capacity * leak_interval_ms * 2)

return {allowed, level, retry_after_ms}
"""


# --------------------------------------------------
# Leaky Bucket enforcement
# --------------------------------------------------

async def enforce_leaky_bucket(
    client_ip: str,
    capacity: int = 10,
    leak_interval_seconds: int = 6,
    endpoint: str = "default",
) -> None:

    key = f"visual_search:leaky_bucket:{endpoint}:{client_ip}"
    leak_interval_ms = leak_interval_seconds * 1000

    start_time = time.perf_counter()

    try:
        redis_client = get_redis()

        result = await redis_client.eval(
            LEAKY_BUCKET_SCRIPT,
            1,
            key,
            capacity,
            leak_interval_ms,
        )

        allowed = int(result[0])
        retry_after_ms = int(result[2])

    except (RedisError, RuntimeError):
        duration_ms = (
            time.perf_counter() - start_time
        ) * 1000

        logger.exception(
            "Redis rate limiter failure | endpoint=%s | duration_ms=%.2f",
            endpoint,
            duration_ms,
        )

        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Rate limiting service is temporarily unavailable.",
        )

    duration_ms = (
        time.perf_counter() - start_time
    ) * 1000

    # Record Redis execution latency and decision.
    logger.info(
        "Leaky Bucket evaluated | endpoint=%s | "
        "allowed=%s | redis_duration_ms=%.2f",
        endpoint,
        bool(allowed),
        duration_ms,
    )

    # Reject requests exceeding bucket capacity.
    if not allowed:
        retry_after = max(
            1,
            math.ceil(retry_after_ms / 1000),
        )

        logger.warning(
            "Rate limit exceeded | endpoint=%s | "
            "retry_after=%s seconds | capacity=%s",
            endpoint,
            retry_after,
            capacity,
        )

        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Rate limit exceeded. Please try again later.",
            headers={"Retry-After": str(retry_after)},
        )
